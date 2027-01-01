//! The sky plugin's join over the engine's rows (moved from engine_backend's
//! environment join test): atmospheres, authored as component instances,
//! reach the rows the sky reads. Placement and gating are read back from
//! the join's outputs. Needs a GPU adapter (lavapipe works); skips without
//! one.

// The plugin as a game links it: its root, with every registration.
use sky_plugin as _;
// The level's wind registers its class and its rows through its root.
use foliage_plugin as _;

use std::sync::Arc;

use engine_backend::scene::{
    SceneWorldExt, SpawnObject, Transform, TransformValue, Visibility, attachments,
};
use helio_core::ENTITY_GENERATIONS_KEY;
use helio_scene_join::{
    BufferHandle, BufferKey, SceneBufferProjection, SceneDerivation, SceneDerivationContext,
};
use pulsar_scenedb::{Entity, SceneDb};

fn device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: helio::required_wgpu_limits(adapter.limits()),
        ..Default::default()
    }))
    .ok()?;
    Some((Arc::new(device), Arc::new(queue)))
}

struct Join {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    join: Box<dyn SceneDerivation>,
    /// The coordinate-space slot every object is in, as the scene join says it.
    space: u32,
}

impl Join {
    fn run(&mut self, scene: &mut SceneDb) -> SceneBufferProjection {
        self.run_after(scene, None)
    }

    /// Run the join after `before` (the scene join, whose lights some
    /// kinds' rows read), as the renderer orders them.
    fn run_after(
        &mut self,
        scene: &mut SceneDb,
        before: Option<&mut Box<dyn SceneDerivation>>,
    ) -> SceneBufferProjection {
        // As the renderer does before it flushes (hidden rows).
        engine_backend::scene::shown::publish(&mut scene.world);
        scene.step();
        let mirror = scene.world.gpu_mirror().expect("mirror attached").clone();
        let mut inputs = SceneBufferProjection::from_store_all(mirror.store());
        let mut generations = None;
        mirror
            .generations()
            .with_buffer(&mut |buffer| generations = Some(buffer.clone()));
        inputs.insert(
            ENTITY_GENERATIONS_KEY,
            BufferHandle {
                buffer: generations.unwrap(),
                epoch: mirror.generations().epoch(),
                row_bytes: 4,
                content_generation: 0,
            },
        );
        let spaces = wgpu::util::DeviceExt::create_buffer_init(
            &*self.device,
            &wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&[self.space; 256]),
                usage: wgpu::BufferUsages::STORAGE,
            },
        );
        inputs.insert(
            helio_scene_join::OBJECT_SPACE_KEY,
            BufferHandle {
                buffer: spaces,
                epoch: 0,
                row_bytes: 4,
                content_generation: u64::from(self.space) + 1,
            },
        );
        let mut encoder = self.device.create_command_encoder(&Default::default());
        if let Some(before) = before {
            let output = before.derive(
                &SceneDerivationContext {
                    device: &self.device,
                    queue: &self.queue,
                    inputs: &inputs,
                    world_origin: glam::DVec3::ZERO,
                },
                &mut encoder,
            );
            for (key, handle) in output.buffers {
                inputs.insert(key, handle);
            }
        }
        let output = self.join.derive(
            &SceneDerivationContext {
                device: &self.device,
                queue: &self.queue,
                inputs: &inputs,
                world_origin: glam::DVec3::ZERO,
            },
            &mut encoder,
        );
        self.queue.submit([encoder.finish()]);
        for (key, handle) in output.buffers {
            inputs.insert(key, handle);
        }
        inputs
    }

    fn read<T: bytemuck::Pod>(&self, out: &SceneBufferProjection, key: &'static str) -> Vec<T> {
        let buffer = &out.get(BufferKey::of(key)).expect("published").buffer;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        self.queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let out = bytemuck::cast_slice(&staging.slice(..).get_mapped_range().unwrap()).to_vec();
        staging.unmap();
        out
    }

    fn row<T: bytemuck::Pod>(
        &self,
        out: &SceneBufferProjection,
        key: &'static str,
        instance: Entity,
    ) -> T {
        self.read::<T>(out, key)[instance.index() as usize]
    }
}

fn place(scene: &mut SceneDb, name: &str, transform: Transform) -> Entity {
    let object = scene
        .world
        .spawn_object(SpawnObject::new(name))
        .expect("spawn object");
    *scene.world.get_mut::<Transform>(object).unwrap() = transform;
    object
}

fn at(position: [f64; 3]) -> Transform {
    Transform::new(TransformValue {
        position,
        ..TransformValue::default()
    })
}

type AtmosphereRow = helio_pass_sky::AtmosphereRow;

#[test]
fn atmospheres_follow_their_owner_and_their_enabled_state() {
    use sky_component::{AtmosphereComponent, AtmospherePlacement};
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    // A planet centred on its owner, and flat ground's air elsewhere (its
    // planet stays below the world origin wherever its owner is).
    let world_object = place(&mut scene, "planet", at([10.0, -20.0, 30.0]));
    let planet = AtmosphereComponent {
        placement: AtmospherePlacement::PlanetAtOwner,
        planet_radius_km: 1737.0,
        ..Default::default()
    };
    let planet =
        pulsar_world_registry::attach_value(&mut scene.world, world_object, planet).unwrap();
    let ground_object = place(&mut scene, "ground", at([5.0, 5.0, 5.0]));
    let ground = pulsar_world_registry::attach_value(
        &mut scene.world,
        ground_object,
        AtmosphereComponent::default(),
    )
    .unwrap();

    engine_backend::scene::ensure_gpu_mirror(&mut scene, Arc::clone(&device), Arc::clone(&queue));
    let mut join = Join {
        space: 0,
        join: engine_backend::scene::environment_join(&device),
        device,
        queue,
    };

    let out = join.run(&mut scene);
    let row: AtmosphereRow = join.row(&out, "atmospheres", planet);
    assert_eq!(row.enabled, 1, "planet placed");
    assert_eq!(row.center, [10.0, -20.0, 30.0], "centred on its owner");
    assert_eq!(row.placement, helio_pass_sky::atmosphere::placement::CENTER);
    assert_eq!(row.bottom_radius, 1737.0);
    let row: AtmosphereRow = join.row(&out, "atmospheres", ground);
    assert_eq!(row.enabled, 1, "ground air placed");
    assert_eq!(row.center, [0.0; 3], "the ground is at the world origin");

    // A planet is turned as its owner, as glam has it; the level's ground is not.
    scene
        .world
        .get_mut::<Transform>(world_object)
        .unwrap()
        .get_mut()
        .rotation = [20.0, 70.0, -35.0];
    let out = join.run(&mut scene);
    let turned: AtmosphereRow = join.row(&out, "atmospheres", planet);
    let [pitch, yaw, roll] = [20.0f32, 70.0, -35.0].map(f32::to_radians);
    let meant = glam::Quat::from_euler(glam::EulerRot::YXZ, yaw, pitch, roll);
    let dot = glam::Quat::from_array(turned.planet_turn).dot(meant);
    assert!(dot.abs() > 0.99999, "{:?} for {meant}", turned.planet_turn);
    let row: AtmosphereRow = join.row(&out, "atmospheres", ground);
    assert_eq!(row.planet_turn, [0.0; 4]);

    // The space its owner is in, also when that alone changes.
    assert_eq!(row.space, 0, "the world's");
    for space in [3, 1] {
        join.space = space;
        let out = join.run(&mut scene);
        for instance in [planet, ground] {
            let row: AtmosphereRow = join.row(&out, "atmospheres", instance);
            assert_eq!((row.space, row.enabled), (space, 1));
        }
    }

    // The air is not a visual of its owner: hiding the owner keeps it.
    scene
        .world
        .get_mut::<Visibility>(world_object)
        .unwrap()
        .visible = false;
    scene
        .world
        .get_mut::<Transform>(world_object)
        .unwrap()
        .get_mut()
        .position = [-1.0, 2.0, -3.0];
    let out = join.run(&mut scene);
    let row: AtmosphereRow = join.row(&out, "atmospheres", planet);
    assert_eq!(row.enabled, 1);
    assert_eq!(row.center, [-1.0, 2.0, -3.0], "follows its owner");

    // A disabled instance or component leaves an inert row; removal clears it.
    attachments::set_enabled(&mut scene.world, planet, false);
    scene
        .world
        .get_mut::<AtmosphereComponent>(ground)
        .unwrap()
        .enabled = false;
    let out = join.run(&mut scene);
    assert_eq!(
        join.row::<AtmosphereRow>(&out, "atmospheres", planet)
            .enabled,
        0
    );
    assert_eq!(
        join.row::<AtmosphereRow>(&out, "atmospheres", ground)
            .enabled,
        0
    );
    attachments::set_enabled(&mut scene.world, planet, true);
    attachments::detach(&mut scene.world, planet);
    let out = join.run(&mut scene);
    assert_eq!(
        join.row::<AtmosphereRow>(&out, "atmospheres", planet)
            .enabled,
        0
    );
}

/// The clouds say whether they keep their own wind, and drift while what
/// carries them blows.
#[test]
fn the_levels_wind_carries_the_clouds() {
    use foliage_component::WindComponent;
    use sky_component::{AtmosphereComponent, clouds_drift};
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    let mut sky = |name: &str, cloud_use_global_wind: bool| {
        let object = place(&mut scene, name, at([0.0; 3]));
        let sky = AtmosphereComponent {
            clouds_enabled: true,
            cloud_coverage: 0.5,
            cloud_use_global_wind,
            cloud_wind: [0.0, 0.0, 7.0],
            ..Default::default()
        };
        pulsar_world_registry::attach_value(&mut scene.world, object, sky).unwrap()
    };
    let (joins, keeps) = (sky("joins", true), sky("keeps", false));

    engine_backend::scene::ensure_gpu_mirror(&mut scene, Arc::clone(&device), Arc::clone(&queue));
    let mut join = Join {
        space: 0,
        join: engine_backend::scene::environment_join(&device),
        device,
        queue,
    };
    let out = join.run(&mut scene);
    for (sky, own) in [(joins, 0), (keeps, 1)] {
        let row: AtmosphereRow = join.row(&out, "atmospheres", sky);
        assert_eq!((row.cloud_own_wind, row.cloud_wind), (own, [0.0, 0.0, 7.0]));
    }
    assert!(clouds_drift(&scene.world), "a level without a wind");

    let object = place(&mut scene, "wind", at([0.0; 3]));
    let wind = WindComponent {
        direction: [2.0, 0.0, 0.0],
        speed: 3.0,
        ..Default::default()
    };
    let wind = pulsar_world_registry::attach_value(&mut scene.world, object, wind).unwrap();
    attachments::set_enabled(&mut scene.world, keeps, false);
    assert!(clouds_drift(&scene.world), "with the level's");

    // A calm wind stills the clouds that join it.
    scene.world.get_mut::<WindComponent>(wind).unwrap().speed = 0.0;
    assert!(!clouds_drift(&scene.world), "nothing moves");
    attachments::set_enabled(&mut scene.world, keeps, true);
    assert!(clouds_drift(&scene.world), "the others drift");

    scene.world.get_mut::<WindComponent>(wind).unwrap().enabled = false;
    attachments::set_enabled(&mut scene.world, keeps, false);
    assert!(clouds_drift(&scene.world), "their own again");
}

/// What the game says of its clouds reaches the passes, each sky's own, and
/// goes with the play.
#[test]
fn what_the_game_says_of_its_clouds_reaches_the_sky() {
    use helio_pass_sky::CloudStateRow;
    use helio_pass_sky::changes::CloudState;
    use sky_component::{AtmosphereComponent, CloudStateSource};
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    let skies = ["home", "moon"].map(|name| {
        let object = place(&mut scene, name, at([0.0; 3]));
        let sky = AtmosphereComponent::default();
        pulsar_world_registry::attach_value(&mut scene.world, object, sky).unwrap()
    });
    engine_backend::scene::ensure_gpu_mirror(&mut scene, Arc::clone(&device), Arc::clone(&queue));
    let mut join = Join {
        space: 0,
        join: engine_backend::scene::environment_join(&device),
        device,
        queue,
    };
    let mut said = |scene: &mut SceneDb| -> Vec<CloudStateRow> {
        let out = join.run(scene);
        let rows: Vec<CloudStateRow> = join.read(&out, "sky_clouds");
        rows.into_iter().filter(|row| row.sky != 0).collect()
    };
    assert_eq!(said(&mut scene), [], "before the game is played");

    let row = |sky: Entity, epoch, radius| CloudStateRow {
        at: [1.0, 2.0, 3.0],
        radius,
        amount: -0.5,
        sky: sky.index() + 1,
        epoch,
        tall: 0.5,
    };
    let mut all: Vec<CloudStateRow> = Vec::new();
    for (sky, changes) in skies.into_iter().zip([2, 1]) {
        let mut rows = [CloudStateRow::default(); CloudState::ROWS as usize];
        rows[0] = row(sky, 5, 0.0);
        rows[1..=changes].fill(row(sky, 0, 0.5));
        all.extend(&rows[..=changes]);
        let source = CloudStateSource::of(&CloudState(rows));
        scene.world.insert(sky, source);
    }
    let mut out = said(&mut scene);
    out.sort_by_key(|row| (row.sky, std::cmp::Reverse(row.epoch)));
    all.sort_by_key(|row| (row.sky, std::cmp::Reverse(row.epoch)));
    assert_eq!(out, all);

    scene.world.remove::<CloudStateSource>(skies[0]);
    let out = said(&mut scene);
    assert_eq!(out.len(), 2, "{out:?}");
    assert!(out.iter().all(|row| row.sky == skies[1].index() + 1));
}

/// The lightning that the eye sees reaches the passes, and is gone with the play.
#[test]
fn lightning_reaches_the_sky() {
    use helio_pass_sky::flashes::{FlashRow, Flashes};
    use sky_component::{AtmosphereComponent, FlashSource};
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    let object = place(&mut scene, "sky", at([0.0; 3]));
    let sky = AtmosphereComponent::default();
    let sky = pulsar_world_registry::attach_value(&mut scene.world, object, sky).unwrap();
    engine_backend::scene::ensure_gpu_mirror(&mut scene, Arc::clone(&device), Arc::clone(&queue));
    let mut join = Join {
        space: 0,
        join: engine_backend::scene::environment_join(&device),
        device,
        queue,
    };
    let mut lit = |scene: &mut SceneDb| -> Vec<FlashRow> {
        let out = join.run(scene);
        let rows: Vec<FlashRow> = join.read(&out, "sky_flashes");
        rows.into_iter().filter(|row| row.light != 0.0).collect()
    };
    assert_eq!(lit(&mut scene), []);
    let mut flashes = Flashes::default();
    let flash = |light, seed| FlashRow {
        at: [1.0, 6362.0, 3.0],
        light,
        ground: [1.5, 6360.0, 3.5],
        // As a float it is no number.
        seed,
        colour: [0.75, 0.84, 1.0],
        _pad: 0,
    };
    // Between two strokes the second gives none.
    (flashes.0[0], flashes.0[1]) = (flash(5.0e5, 0x7fc0_1234), flash(0.0, 7));
    flashes.0[7] = flash(2.0, 0xffff_ffff);
    scene.world.insert(sky, FlashSource::of(&flashes));
    assert_eq!(lit(&mut scene), [flashes.0[0], flashes.0[7]]);
    scene.world.remove::<FlashSource>(sky);
    assert_eq!(lit(&mut scene), []);
}

/// The weather that is simulated for a sky reaches the passes: the newest map
/// under its sky's row, and none once nobody simulates it.
#[test]
fn a_skys_simulated_weather_reaches_it() {
    use helio_pass_sky::atmosphere::WEATHER_CELLS_BUFFER;
    use helio_pass_sky::weather_map::{Faces, Region, WeatherMap};
    use sky_component::{AtmosphereComponent, WeatherMapSource};
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    let [home, moon] = ["home", "moon"].map(|name| {
        let object = place(&mut scene, name, at([0.0; 3]));
        let sky = AtmosphereComponent::default();
        pulsar_world_registry::attach_value(&mut scene.world, object, sky).unwrap()
    });
    engine_backend::scene::ensure_gpu_mirror(&mut scene, Arc::clone(&device), Arc::clone(&queue));
    let mut join = Join {
        space: 0,
        join: engine_backend::scene::environment_join(&device),
        device,
        queue,
    };
    let mut told = |scene: &mut SceneDb, sky: Entity| -> Vec<[u32; 4]> {
        let out = join.run(scene);
        let handles: Vec<[u32; 2]> = join.read(&out, "sky_weather_cells::handles");
        let Some([from, count]) = handles.get(sky.index() as usize).copied() else {
            return Vec::new();
        };
        let cells: Vec<[u32; 4]> = join.read(&out, WEATHER_CELLS_BUFFER);
        cells[from as usize..][..count as usize].to_vec()
    };
    assert!(told(&mut scene, home).is_empty(), "nobody simulates it");

    const SIDE: usize = 4;
    let faces = Faces::new(SIDE);
    let map = |anomaly: f32| {
        let regions = |more: f32| -> Vec<Region> {
            let region = |cell: usize| Region {
                anomalies: [anomaly + more + cell as f32 * 0.01; 3],
                ..Region::default()
            };
            (0..6 * SIDE * SIDE).map(region).collect()
        };
        WeatherMap::new(&faces, [&regions(0.0), &regions(0.5)], None)
    };
    let maps = [0.1, 0.2, 0.3].map(map);
    for (sky, map) in [(home, &maps[0]), (moon, &maps[1])] {
        scene.world.insert(sky, WeatherMapSource::of(map));
    }
    assert_eq!(told(&mut scene, home), maps[0].cells().to_vec());
    assert_eq!(told(&mut scene, moon), maps[1].cells().to_vec());

    scene.world.insert(home, WeatherMapSource::of(&maps[2]));
    assert_eq!(told(&mut scene, home), maps[2].cells().to_vec());
    assert_eq!(told(&mut scene, moon), maps[1].cells().to_vec());

    scene.world.remove::<WeatherMapSource>(home);
    assert!(told(&mut scene, home).is_empty());
    assert_eq!(told(&mut scene, moon), maps[1].cells().to_vec());
}
