//! Where lightning strikes in the simulated weather, for `pulsar_air`.
//!
//! The weather says how often there is a flash over each km² of a wide country
//! ([`weather_sim::Sky::flashes`]). Its storms make them ([`crate::storms`]): what
//! each does follows from the storm and the clock. So nothing is kept, and all
//! players see the same flashes.

use std::f64::consts::PI;
use std::ops::Range;

use engine_backend::scene::level_streaming::sources::streaming_sources;
use glam::DVec3;
use pulsar_air::lightning::Flash;
use pulsar_component_lifecycle::SessionScope;
use pulsar_events::gamma::{DynValue, EventDescriptor, FieldType};
use pulsar_scenedb::{Entity, World};
use pulsar_solids::Ray;
use pulsar_world_registry::pulsar_script_vm::{EventDecl, EventField, Type};
use pulsar_world_registry::{SystemContext, queue_component_event};
use weather_sim::Dice;

#[cfg(feature = "gpu")]
use crate::clouds;

use crate::clouds::Sky;
use crate::storms::{EACH_KM2, Places, Storm, Storms, dice};

/// Flashes a second of a storm, as the mean of its life: 3 a minute.
const EACH_SECOND: f64 = 3.0 / 60.0;
/// How far most of its flashes are from its middle, m.
const WIDE: f64 = 3_000.0;
/// No flash is farther than so many times that.
const WIDEST: f64 = 3.0;
/// Its flashes are drawn for so many seconds at once: one at most in each.
const SLICE: f64 = 1.0;
/// This part of the flashes meets the ground.
const TO_GROUND: f64 = 0.25;

/// Around 0, mostly not farther than 1.
fn spread(dice: &mut Dice) -> [f64; 2] {
    let far = (-2.0 * (1.0 - dice.roll()).ln()).sqrt().min(WIDEST);
    let (sin, cos) = (2.0 * PI * dice.roll()).sin_cos();
    [far * cos, far * sin]
}

/// How many times the lightning of storms side by side a country has with
/// `flashes` a second over each km².
pub(crate) fn storms_side_by_side(flashes: f64) -> f64 {
    flashes * EACH_KM2 / EACH_SECOND
}

/// The flash of `storm` in one part of the time, if it has one then, where the
/// country round it has `country` flashes a second over each km². Of its clouds,
/// from `low` to `high` (m), the share `left` is still there.
fn flash(
    places: &Places,
    storm: &Storm,
    slice: i64,
    [low, high]: [f64; 2],
    country: f64,
    left: impl Fn(DVec3) -> f64,
) -> Option<(f64, Flash)> {
    // One of a small planet has as many as Earth's.
    let here = EACH_SECOND * storm.of(storms_side_by_side(country)) * SLICE;
    if here <= 0.0 {
        return None;
    }
    let Storm { cube, number, .. } = *storm;
    let mut dice = dice(places.seed, &[cube.x, cube.y, cube.z, number, slice]);
    let (chance, begins) = (dice.roll(), dice.roll());
    if chance >= here {
        return None;
    }
    let (right, front) = storm.up.any_orthonormal_pair();
    let along = |[x, y]: [f64; 2], wide: f64| (right * x + front * y) * wide / places.radius;
    let wide = WIDE * places.smaller;
    let up = (storm.up + along(spread(&mut dice), wide)).normalize();
    if chance >= here * left(up) {
        return None;
    }
    let deep = low + (0.2 + 0.6 * dice.roll()) * (high - low);
    let foot = spread(&mut dice);
    let to_ground = dice.roll() < TO_GROUND;
    // A few are far stronger than most.
    let strength = (0.6 * spread(&mut dice)[0]).exp() as f32;
    let seed = (dice.roll() * (1u64 << 53) as f64) as u64;
    let flash = Flash {
        seed,
        age: 0.0,
        at: up * (places.radius + deep),
        ground: to_ground.then(|| (up + along(foot, 0.3 * wide)).normalize() * places.radius),
        strength,
    };
    Some(((slice as f64 + begins) * SLICE, flash))
}

impl Storms<'_> {
    /// The part of the time that is so many seconds ago.
    fn slice(&self, ago: f64) -> i64 {
        ((self.clock - ago) / SLICE).floor() as i64
    }

    /// The flashes of `slice` up to `reach` metres from `place`, each with the time
    /// that it begins at.
    fn struck(&self, place: DVec3, reach: f64, slice: i64, mut each: impl FnMut(f64, Flash)) {
        let from_centre = self.sky.local(place);
        let deck = [self.sky.row.cloud_bottom, self.sky.row.cloud_top];
        let deck = deck.map(|km| f64::from(km) * 1000.0);
        // A storm does not end within a part of the time.
        let middle = (slice as f64 + 0.5) * SLICE;
        let wide = reach + WIDEST * WIDE * self.places.smaller;
        for storm in self.places.storms(from_centre, wide, middle) {
            let country = self.flashes(storm.up);
            let left = |up| self.left(up);
            let flash = flash(&self.places, &storm, slice, deck, country, left);
            let Some((begins, mut flash)) = flash else {
                continue;
            };
            if flash.at.distance(from_centre) <= reach {
                flash.at = self.sky.in_world(flash.at);
                flash.ground = flash.ground.map(|ground| self.sky.in_world(ground));
                each(begins, flash);
            }
        }
    }
}

/// The flashes up to `reach` metres from `place` that are as old as `ages`
/// says.
pub fn around(world: &World, place: DVec3, reach: f64, ages: Range<f32>, into: &mut Vec<Flash>) {
    let Some(sky) = Sky::over(world, place) else {
        return;
    };
    let Some(storms) = Storms::over(world, &sky) else {
        return;
    };
    let [newest, oldest] = [ages.start, ages.end].map(f64::from);
    for slice in storms.slice(oldest)..=storms.slice(newest) {
        storms.struck(place, reach, slice, |begins, mut flash| {
            let age = storms.clock - begins;
            if (newest..oldest).contains(&age) {
                flash.age = age as f32;
                into.push(flash);
            }
        });
    }
}

/// A component's event: lightning strikes the ground less than [`TOLD`] from
/// where somebody plays. It says where, in the world, and how strong the flash
/// is: 1 is the usual one.
pub const STRUCK: &str = "AtmosphereComponent.lightning_struck";
const SAYS: [&str; 4] = ["x", "y", "z", "strength"];
/// m.
pub const TOLD: f64 = 5_000.0;

/// The event's shape, for the plugin's root.
pub fn struck_descriptor() -> EventDescriptor {
    EventDescriptor::dynamic(STRUCK, SAYS.map(|field| (field, FieldType::F64)))
}

/// The same for scripts.
pub fn struck_declaration() -> EventDecl {
    EventDecl {
        name: STRUCK.to_owned(),
        fields: SAYS.map(|field| EventField::new(field, Type::Float)).into(),
    }
}

/// Up to when the lightning of a session's skies was told of.
struct Told {
    sky: Entity,
    /// Seconds of the game since its weather began.
    clock: f64,
}

/// Tells scripts what lightning struck since the last frame.
pub(crate) fn tell(world: &mut World, scope: &mut SessionScope) {
    /// What went by at once in more seconds than these nobody saw.
    const LONGEST: f64 = 2.0;
    let sources = streaming_sources(world);
    let Some(over) = sources
        .first()
        .and_then(|source| Sky::over(world, source.position.into()))
    else {
        return;
    };
    let sky = over.instance;
    let Some(clock) = Storms::over(world, &over).map(|storms| storms.clock) else {
        return;
    };
    let told = scope.insert_resource(Told { sky, clock });
    let since = told
        .filter(|told| told.sky == sky)
        .map_or(0.0, |told| clock - told.clock);
    if !(since > 0.0 && since <= LONGEST) {
        return;
    }
    let mut new = Vec::new();
    for source in sources.iter() {
        around(
            world,
            source.position.into(),
            TOLD,
            0.0..since as f32,
            &mut new,
        );
    }
    // Two who play near each other see the same ones.
    new.sort_by_key(|flash| flash.seed);
    new.dedup_by_key(|flash| flash.seed);
    for flash in new {
        let Some(ground) = flash.ground else { continue };
        let way = ground - flash.at;
        let met = pulsar_solids::raycast(
            world,
            &Ray {
                from: flash.at,
                way: way.normalize_or_zero(),
                // The land may lie lower than the planet's height of 0.
                reach: 2.0 * way.length(),
            },
        );
        let ground = met.map_or(ground, |met| {
            flash.at + way.normalize_or_zero() * met.distance
        });
        let says = [ground.x, ground.y, ground.z, f64::from(flash.strength)];
        queue_component_event(world, sky, STRUCK, says.map(DynValue::F64).into());
    }
}

/// One frame of the lightning, on the game thread, in the clouds as they are now.
pub fn step(ctx: &mut SystemContext<'_>) {
    let scope = ctx.runtime.scope_mut();
    if !scope.kind().is_playing() {
        // A game may have ended within a flash.
        #[cfg(feature = "gpu")]
        put_out(ctx.world);
        return;
    }
    tell(ctx.world, scope);
    #[cfg(feature = "gpu")]
    draw(ctx.world, scope);
}

/// How far one sees lightning, m.
#[cfg(feature = "gpu")]
const SEEN: f64 = 120_000.0;
/// Flashes that light the ground at once at most: those that light most of it.
#[cfg(feature = "gpu")]
const LAMPS: usize = 2;
/// Of the light of a flash in the clouds so much comes out under them.
#[cfg(feature = "gpu")]
const UNDER_CLOUDS: f32 = 0.3;

/// The flashes that the eye of a session can see.
#[cfg(feature = "gpu")]
#[derive(Default)]
struct InSight {
    sky: Option<Entity>,
    /// The part of the time up to which they are found.
    found: i64,
    /// Each with the time it begins at.
    flashes: Vec<(f64, Flash)>,
    drawn: helio_pass_sky::flashes::Flashes,
}

/// Where the light of `flash` comes from that lights the ground: the clouds
/// under it, or its bolt.
#[cfg(feature = "gpu")]
fn lamp_of(flash: &Flash, colour: [f32; 3]) -> (DVec3, helio_light_api::LiveLight) {
    let light = flash.light();
    let (at, light, radius) = match flash.ground {
        Some(ground) => (flash.at.lerp(ground, 0.5), light, 30.0),
        None => (flash.at, light * UNDER_CLOUDS, 500.0),
    };
    let live = helio_light_api::LiveLight {
        intensity: colour.map(|part| part * light),
        radius,
        is_surface: false,
    };
    (at, live)
}

/// An object that lights the ground as lightning does: which of them it is.
#[cfg(feature = "gpu")]
struct Lamp(usize);

/// Those of `flashes` that shine now, the ones that light most of what is round
/// `eye` first.
#[cfg(feature = "gpu")]
pub fn brightest(flashes: impl Iterator<Item = Flash>, eye: DVec3) -> Vec<Flash> {
    let there =
        |flash: &Flash| f64::from(flash.light()) / eye.distance_squared(flash.at).max(1.0e6);
    let mut lit: Vec<(f64, Flash)> = flashes.map(|flash| (there(&flash), flash)).collect();
    lit.retain(|(there, _)| *there > 0.0);
    lit.sort_by(|a, b| b.0.total_cmp(&a.0));
    lit.into_iter().map(|(_, flash)| flash).collect()
}

/// The first of `flashes` as the passes draw them, each in its colour of
/// `colours`, over a planet with this `centre`.
#[cfg(feature = "gpu")]
pub fn rows_of(
    flashes: &[Flash],
    colours: &[[f32; 3]],
    centre: DVec3,
) -> helio_pass_sky::flashes::Flashes {
    let km = |place: DVec3| ((place - centre) * 0.001).as_vec3().to_array();
    let mut rows = helio_pass_sky::flashes::Flashes::default();
    for ((row, flash), colour) in rows.0.iter_mut().zip(flashes).zip(colours) {
        *row = helio_pass_sky::flashes::FlashRow {
            at: km(flash.at),
            light: flash.light(),
            ground: flash.ground.map_or([0.0; 3], km),
            seed: (flash.seed >> 20) as u32,
            colour: *colour,
            _pad: 0,
        };
    }
    rows
}

/// Lights the ground with the first of `flashes`. An object that did stays, dark,
/// between two strokes.
#[cfg(feature = "gpu")]
pub fn shine(world: &mut World, flashes: &[Flash], colours: &[[f32; 3]]) {
    use pulsar_scene_model::{Transform, Transient, Visibility};
    let mut objects = [None; LAMPS];
    for (object, lamp) in world.query::<&Lamp>() {
        objects[lamp.0] = Some(object);
    }
    for (which, object) in objects.into_iter().enumerate() {
        let lamp = flashes
            .get(which)
            .zip(colours.get(which))
            .map(|(flash, colour)| lamp_of(flash, *colour));
        let place = lamp.map(|(at, _)| {
            let mut place = Transform::default().load();
            place.position = at.to_array();
            Transform::new(place)
        });
        let live = lamp.map_or_else(Default::default, |(_, live)| live);
        match (object, place) {
            (Some(object), place) => {
                if let Some(place) = place {
                    world.insert(object, place);
                }
                world.insert(object, live);
            }
            (None, Some(place)) => {
                // No id or name, so nothing lists or saves it.
                let bundle = (place, Visibility::default(), Transient, live, Lamp(which));
                world.spawn_bundle(bundle);
            }
            (None, None) => {}
        }
    }
}

/// Removes what lit the ground.
#[cfg(feature = "gpu")]
pub(crate) fn put_out(world: &mut World) {
    use pulsar_scene_model::SceneWorldExt as _;
    let lamps: Vec<Entity> = world.query::<&Lamp>().map(|(object, _)| object).collect();
    for lamp in lamps {
        world.despawn_tree(lamp);
    }
}

/// Tells the passes of the lightning that the eye sees now.
#[cfg(feature = "gpu")]
pub(crate) fn draw(world: &mut World, scope: &mut SessionScope) {
    use helio_pass_sky::flashes::Flashes;
    let eye = scope
        .resource::<pulsar_world_registry::ViewPose>()
        .map(|eye| DVec3::from_array(eye.position));
    let mut seen = scope.remove_resource::<InSight>().unwrap_or_default();
    let over = eye.and_then(|eye| Some((eye, Sky::over(world, eye)?)));
    let storms = over
        .as_ref()
        .and_then(|(eye, sky)| Some((*eye, Storms::over(world, sky)?)));
    let sky = storms.as_ref().map(|(_, storms)| storms.sky.instance);
    let mut rows = Flashes::default();
    let mut lit = Vec::new();
    let mut colours = Vec::new();
    if let Some((eye, storms)) = &storms {
        profiling::profile_scope!("Weather::Lightning");
        let now = storms.slice(0.0);
        if seen.sky != sky || seen.found > now {
            (seen.found, seen.flashes) = (i64::MIN, Vec::new());
        }
        let last = f64::from(Flash::LASTS);
        for slice in seen.found.saturating_add(1).max(storms.slice(last))..=now {
            storms.struck(*eye, SEEN, slice, |begins, flash| {
                seen.flashes.push((begins, flash));
            });
        }
        seen.found = now;
        seen.flashes
            .retain(|(begins, _)| storms.clock - begins < last);
        let now = seen.flashes.iter().map(|(begins, flash)| Flash {
            age: (storms.clock - begins) as f32,
            ..*flash
        });
        lit = brightest(now, *eye);
        let all = clouds::lightnings(world, storms.sky.instance);
        colours = lit
            .iter()
            .map(|flash| {
                let up = storms.sky.point(flash.at).normalize();
                let weather = storms.sky.weather.as_ref();
                let shares = weather.map_or_else(Default::default, |weather| weather.shares(up));
                clouds::lightning_colour(&all, &shares)
            })
            .collect();
        rows = rows_of(&lit, &colours, storms.sky.centre);
    }
    if seen.flashes.is_empty() {
        put_out(world);
    } else {
        shine(world, &lit, &colours);
    }
    if seen.sky != sky {
        if let Some(was) = seen.sky.filter(|was| world.is_alive(*was)) {
            world.remove::<crate::FlashSource>(was);
        }
        seen.drawn = Flashes::default();
    }
    if let Some(sky) = sky.filter(|_| seen.drawn != rows) {
        world.insert(sky, crate::FlashSource::of(&rows));
        seen.drawn = rows;
    }
    seen.sky = sky;
    scope.insert_resource(seen);
}

#[cfg(test)]
mod tests {
    use super::*;

    const EARTH: f64 = 6.36e6;
    const DECK: [f64; 2] = [1_500.0, 6_000.0];

    /// The flashes of `seconds` that storms within `reach` of `at` have.
    fn flashes(places: &Places, at: DVec3, reach: f64, seconds: i64, often: f64) -> Vec<Flash> {
        let mut all = Vec::new();
        for slice in 0..seconds {
            let wide = reach + WIDEST * WIDE;
            for storm in places.storms(at, wide, slice as f64 + 0.5) {
                let flash = flash(places, &storm, slice, DECK, often, |_| 1.0);
                all.extend(flash.filter(|(_, flash)| flash.at.distance(at) <= reach));
            }
        }
        all.iter().map(|(_, flash)| *flash).collect()
    }

    /// A wide country has as many flashes as its weather says, wherever on the
    /// planet it is.
    #[test]
    fn a_country_has_as_many_flashes_as_the_weather_says() {
        // Few storms, some, and more than there is room for at the usual strength.
        for an_hour in [0.01, 0.05, 0.4] {
            let (often, reach, seconds) = (an_hour / 3600.0, 400_000.0, 60);
            let mut found = 0;
            for seed in 0..8 {
                let up = DVec3::new(0.3, seed as f64 - 4.0, 0.5).normalize();
                found += flashes(
                    &Places::new(EARTH, seed, DVec3::ZERO),
                    up * EARTH,
                    reach,
                    seconds,
                    often,
                )
                .len();
            }
            let meant = 8.0 * often * PI * reach * reach * 1.0e-6 * seconds as f64;
            // The first has 200 storms, each of its own strength, and 670 flashes.
            let share = found as f64 / meant;
            assert!((share - 1.0).abs() < 0.2, "{found} of {meant}");
        }
    }

    /// Flashes come from storms: one place has many, and most have none.
    #[test]
    fn storms_have_the_flashes() {
        let planet = Places::new(EARTH, 7, DVec3::ZERO);
        let at = DVec3::Y * EARTH;
        let found = flashes(&planet, at, 300_000.0, 600, 0.05 / 3600.0);
        let near = |place: DVec3| {
            let is_near = |flash: &&Flash| flash.at.distance(place) < 10_000.0;
            found.iter().filter(is_near).count()
        };
        let places = (0..400).map(|i| {
            let (x, z) = (f64::from(i % 20) - 9.5, f64::from(i / 20) - 9.5);
            near(DVec3::new(x * 20_000.0, EARTH, z * 20_000.0).normalize() * EARTH)
        });
        let counts: Vec<usize> = places.collect();
        let calm = counts.iter().filter(|count| **count == 0).count();
        let most = counts.iter().max().copied().unwrap_or(0);
        // In 10 minutes. As one everywhere, each place would have 3.
        assert!(calm > 200 && most > 10, "{calm} calm, {most} at most");
    }

    /// Two players some way from each other see the same flashes between them.
    #[test]
    fn all_players_see_the_same_flashes() {
        let planet = Places::new(EARTH, 7, DVec3::ZERO);
        let ours = DVec3::Y * EARTH;
        let theirs = DVec3::new(60_000.0, EARTH, 20_000.0).normalize() * EARTH;
        let seen = |at| flashes(&planet, at, 80_000.0, 900, 0.05 / 3600.0);
        let (us, them) = (seen(ours), seen(theirs));
        let shared: Vec<_> = us
            .iter()
            .filter(|flash| flash.at.distance(theirs) <= 80_000.0)
            .collect();
        assert!(shared.len() > 20, "only {}", shared.len());
        assert!(shared.iter().all(|flash| them.contains(flash)));
    }

    /// The flashes are in the clouds and a part of them meets the ground near
    /// under, on a planet of any size.
    #[test]
    fn a_flash_is_in_the_clouds() {
        for (radius, often) in [(EARTH, 1.0e-4), (50_000.0, 1.0e-4), (7.0e7, 1.0e-4)] {
            let planet = Places::new(radius, 3, DVec3::ZERO);
            let at = DVec3::new(0.6, 0.0, -0.8) * radius;
            let found = flashes(&planet, at, 100_000.0, 600, often);
            assert!(found.len() > 100, "{} at {radius}", found.len());
            for flash in &found {
                let height = flash.at.length() - radius;
                assert!((DECK[0]..DECK[1]).contains(&height), "{height}");
                if let Some(ground) = flash.ground {
                    assert!((ground.length() - radius).abs() < 1.0e-3);
                    assert!(ground.distance(flash.at) < 0.2 * radius.min(6.0e4) + 6_000.0);
                }
            }
            let met = found.iter().filter(|flash| flash.ground.is_some()).count();
            let share = met as f64 / found.len() as f64;
            assert!((share - TO_GROUND).abs() < 0.12, "{share}");
        }
    }
}
