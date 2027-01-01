//! Where the clouds are in the game that is played, what it took from them and
//! what it added.
//!
//! The clouds are the weather's: nothing keeps them, and
//! [`helio_pass_sky::weather`] says what there is over a place. A game keeps
//! how far the wind has carried them, and its [`Change`]s: a round piece of
//! sky where some share of the clouds is gone, or of the clear sky is filled.
//! They drift along and fade. It tells the passes that draw them where they are
//! from time to time ([`TOLD_EVERY`]) and in between the frame's clock carries
//! them on, so what a game collects is what its player sees.

mod kept;
pub use kept::{before_save, hear, news};

use std::sync::atomic::AtomicU64;

use glam::{DQuat, DVec3, EulerRot, Vec3};
use helio_pass_sky::changes::{self, CloudState, CloudStateRow};
use helio_pass_sky::weather::{self, Carried};
use helio_pass_sky::{AtmosphereRow, MORE_DECKS, placement};
use pulsar_air::clouds::Clouds;
use pulsar_air::weather::{Drops, Weather};
use pulsar_class::replication::has_authority;
use pulsar_component_lifecycle::{ActorCx, WorldActor};
use pulsar_scene_model::attachments;
use pulsar_scene_model::hierarchy_transform::world_transform_of;
use pulsar_scenedb::{Entity, World, component_methods};
use pulsar_world_registry::SystemContext;

use crate::AtmosphereComponent;
use crate::climate::{self, ClimateComponent};
use crate::storms::Storms;
use crate::weather::{Seen, WeatherInPlay};
use weather_sim::Lightning;

/// Seconds between two words on where the clouds are.
const TOLD_EVERY: f64 = 10.0;
/// Seconds between two pictures of changes that only fade.
const FADES_EVERY: f64 = 0.25;
/// The part of a step of the simulated weather that is a new picture: less than
/// shows.
const LATER_STEP: f32 = 1.0 / 64.0;
/// Metres around a place that are changed at least: the weather has nothing
/// finer.
pub const NARROWEST: f64 = 200.0;
/// How much of its layer a cloud fills, where there is no gap in the clouds:
/// the billows leave about half of it, less where they are flat
/// ([`filled`]).
const BILLOWS: f64 = 0.5;

/// The clouds of a sky, on its component's instance while a game is played.
#[derive(Debug, Default)]
pub struct CloudsInPlay {
    pub carried: Carried,
    pub changes: Vec<Change>,
    /// What flies through them now ([`Self::cut`]).
    holes: Vec<Hole>,
    /// The last word on where they are.
    word: Carried,
    epoch: u32,
    since_word: f64,
    since_picture: f64,
    /// How far the simulated weather was from the earlier time of its map to
    /// the later one in the last picture.
    later: f32,
    /// It had storms in it.
    stormy: bool,
    /// Something changed since the last picture.
    changed: bool,
    /// Goes up with all that players are told ([`news`]), and what it was when
    /// they were.
    version: u64,
    told: AtomicU64,
}

/// What was done to the clouds somewhere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Change {
    /// Its middle, from the planet's centre, in the planet's axes (km).
    pub at: DVec3,
    /// km.
    pub radius: f64,
    /// How much of the clouds in its middle is gone (down to -1), or how much
    /// of the clear sky there they fill (up to 1).
    pub amount: f64,
}

/// A round hole in the clouds at its own height, for the look alone: where a ship
/// flies through. Nothing is taken: a [`Change`] is what a game collects, and one
/// is all heights of the layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hole {
    /// Its middle, from the planet's centre, in the planet's axes (km).
    pub at: DVec3,
    /// km. As narrow as one likes; the clouds' own billows are its edge.
    pub radius: f64,
    /// How much of the clouds in it is gone (0 to 1): all of that to 0.7 of the
    /// radius, and less from there to its edge.
    pub amount: f64,
    /// It goes on to the next hole of the list: the two are a tube.
    pub goes_on: bool,
}

/// A sky with clouds, and where its planet is.
pub(crate) struct Sky {
    pub instance: Entity,
    pub row: AtmosphereRow,
    /// World metres.
    pub centre: DVec3,
    /// How the planet is turned in the world. Its weather, clouds and storms are
    /// in its own axes, and so turn with its ground.
    pub turn: DQuat,
    /// m³ in a m³ of cloud.
    water: f64,
    /// m/s under clouds without gaps, and the cover that it begins with.
    rain: f64,
    rain_from: f64,
    /// The planet's weather, where it is simulated.
    pub weather: Option<Seen>,
}

/// The middle of the planet of the sky `instance`, in the world.
pub(crate) fn middle(world: &World, instance: Entity, row: &AtmosphereRow) -> Option<DVec3> {
    match row.placement {
        placement::GROUND_AT_ORIGIN => Some(DVec3::Y * (f64::from(row.bottom_radius) * -1000.0)),
        placement::CENTER => {
            let owner = attachments::owner_of(world, instance)?;
            Some(DVec3::from_array(
                world_transform_of(world, owner)?.position,
            ))
        }
        _ => None,
    }
}

/// How the planet of the sky `instance` is turned in the world: as the object
/// that it is the sky of. A level's own ground does not turn.
pub(crate) fn turned(world: &World, instance: Entity, row: &AtmosphereRow) -> DQuat {
    let owner = (row.placement == placement::CENTER)
        .then(|| attachments::owner_of(world, instance))
        .flatten();
    let rotation = owner.and_then(|owner| world_transform_of(world, owner));
    rotation.map_or(DQuat::IDENTITY, |transform| {
        let [pitch, yaw, roll] = transform.rotation.map(|v| f64::from(v).to_radians());
        DQuat::from_euler(EulerRot::YXZ, yaw, pitch, roll)
    })
}

impl Sky {
    /// `place` from the planet's centre, in the planet's axes (m).
    pub fn local(&self, place: DVec3) -> DVec3 {
        self.turn.inverse() * (place - self.centre)
    }

    /// Where `local` ([`Self::local`]) is in the world.
    pub fn in_world(&self, local: DVec3) -> DVec3 {
        self.centre + self.turn * local
    }

    fn of(world: &World, instance: Entity, sky: &AtmosphereComponent) -> Option<Self> {
        if !sky.enabled || !attachments::is_enabled(world, instance) {
            return None;
        }
        let row = sky.to_row();
        let centre = middle(world, instance, &row)?;
        let turn = turned(world, instance, &row);
        Some(Self {
            instance,
            row,
            centre,
            turn,
            water: f64::from(sky.cloud_water_g_per_m3.max(0.0)) * 1e-6,
            rain: f64::from(sky.rain_mm_per_hour.max(0.0)) * 0.001 / 3600.0,
            rain_from: f64::from(sky.rain_cloud_cover.clamp(0.0, 1.0)),
            weather: world
                .get::<WeatherInPlay>(instance)
                .and_then(WeatherInPlay::seen),
        })
    }

    fn all(world: &World) -> impl Iterator<Item = Self> {
        world
            .query::<&AtmosphereComponent>()
            .filter_map(|(instance, sky)| Self::of(world, instance, sky))
    }

    fn has_clouds(&self) -> bool {
        self.row.clouds_enabled != 0
    }

    /// The sky over `place`: the one whose ground is nearest.
    pub fn over(world: &World, place: DVec3) -> Option<Self> {
        Self::all(world).min_by(|a, b| a.height(place).abs().total_cmp(&b.height(place).abs()))
    }

    /// Metres that `place` is over the planet's ground.
    fn height(&self, place: DVec3) -> f64 {
        place.distance(self.centre) - f64::from(self.row.bottom_radius) * 1000.0
    }

    /// From the planet's centre to the clouds' bottom, km.
    pub fn shell(&self) -> f64 {
        f64::from(self.row.bottom_radius + self.row.cloud_bottom)
    }

    /// Whether the clouds are over `place`, not under it.
    fn is_under(&self, place: DVec3) -> bool {
        place.distance(self.centre) * 0.001 <= self.shell()
    }

    /// The point of the clouds' bottom over `place`, from the planet's centre,
    /// in its axes (km).
    pub fn point(&self, place: DVec3) -> DVec3 {
        let up = self.local(place).try_normalize().unwrap_or(DVec3::Y);
        up * self.shell()
    }

    /// m³ of water over `area` m² without a gap in the clouds, in that `weather`.
    fn full(&self, area: f64, weather: &weather::Weather) -> f64 {
        let thickness = f64::from(self.row.cloud_top - self.row.cloud_bottom).max(0.0) * 1000.0;
        area * thickness * filled(weather) * self.water
    }

    /// The clouds at a point ([`Self::point`]) with the `towers` of storms and
    /// `changes`: how much of the sky they hide, and what they are without the
    /// changes.
    pub fn at<'a>(
        &self,
        carried: &Carried,
        towers: &[Change],
        changes: impl Iterator<Item = &'a Change>,
        point: DVec3,
    ) -> (f64, weather::Weather) {
        let regions = self.weather.as_ref().map(Seen::regions);
        let mut weather = weather::over(&self.row, carried, regions, point);
        let raised = changes::raised(self.near(towers.iter(), point));
        weather.cover = 1.0 - (1.0 - weather.cover) * (1.0 - raised);
        weather.kind = weather.kind.max(raised);
        (
            self.changed(f64::from(weather.cover), changes, point),
            weather,
        )
    }

    /// `cover` at a point ([`Self::point`]) with `changes`.
    pub fn changed<'a>(
        &self,
        cover: f64,
        changes: impl Iterator<Item = &'a Change>,
        point: DVec3,
    ) -> f64 {
        f64::from(changes::changed(cover as f32, self.near(changes, point)))
    }

    /// How far `point` is from each of `changes`, as a share of its radius, and its
    /// amount.
    fn near<'a>(
        &self,
        changes: impl Iterator<Item = &'a Change>,
        point: DVec3,
    ) -> impl Iterator<Item = (f32, f32)> {
        changes.map(move |change| {
            let away = point.distance(self.on_shell(change.at)) / change.radius;
            (away as f32, change.amount as f32)
        })
    }

    /// The clouds over `place`, and what rains there from storms, where the weather
    /// has them.
    fn with_storms(
        &self,
        clouds: &CloudsInPlay,
        place: DVec3,
    ) -> (f64, weather::Weather, Option<f64>) {
        let point = self.point(place);
        let up = point.normalize();
        let storms = Storms::of(self, clouds);
        let towers = storms.as_ref().map(|storms| storms.towers(up, 0.0));
        let (cover, whole) = self.at(
            &clouds.carried,
            towers.as_deref().unwrap_or_default(),
            clouds.changes.iter(),
            point,
        );
        (cover, whole, storms.map(|storms| storms.rain(up)))
    }

    /// The share of the sky over `place` that the decks beside the cloud layer
    /// leave open.
    fn open_beside(&self, carried: &Carried, place: DVec3) -> f64 {
        let regions = self.weather.as_ref().map(Seen::regions);
        let up = self.local(place);
        let height = self.height(place) * 0.001;
        let over = |deck: &usize| {
            let bottom = f64::from(self.row.cloud_decks[*deck - 1].bottom);
            self.row.has_deck(*deck) && height <= bottom.max(0.0)
        };
        let open = |deck| {
            let there = weather::deck_over(&self.row, deck, carried, regions, up);
            1.0 - f64::from(there.cover)
        };
        (1..=MORE_DECKS).filter(over).map(open).product()
    }

    /// The wind blows straight on and the layer is round.
    fn on_shell(&self, at: DVec3) -> DVec3 {
        at.try_normalize().unwrap_or(DVec3::Y) * self.shell()
    }

    /// What a change of the clouds `radius` metres around `place` can move.
    fn around(&self, clouds: &CloudsInPlay, place: DVec3, radius: f64) -> Around {
        let middle = self.point(place);
        let mut change = Change {
            at: middle,
            radius: radius * 0.001,
            amount: 0.0,
        };
        // The same place again: one change does for both.
        let same = |old: &Change| {
            self.on_shell(old.at).distance(middle) < 0.25 * change.radius
                && (old.radius / change.radius - 1.0).abs() < 0.1
        };
        let index = clouds.changes.iter().position(same);
        if let Some(index) = index {
            change = clouds.changes[index];
        }
        let middle = self.on_shell(change.at);
        let storms = Storms::of(self, clouds);
        let towers = storms.map(|storms| storms.towers(middle.normalize(), radius));
        let towers = towers.unwrap_or_default();
        let (right, ahead) = middle.normalize().any_orthonormal_pair();
        let (mut cover, mut most, mut room, mut all) = (0.0, 0.0, 0.0, 0.0);
        for (share, angle) in PLACES {
            let (sin, cos) = angle.sin_cos();
            let point = middle + (right * cos + ahead * sin) * (share * change.radius);
            let others = clouds.changes.iter().enumerate();
            let others = others.filter_map(|(i, other)| (Some(i) != index).then_some(other));
            let (without, whole) = self.at(&clouds.carried, &towers, others, point);
            let weight = inside(share);
            let with = [(share as f32, change.amount as f32)];
            cover += f64::from(changes::changed(without as f32, with.into_iter())) * weight;
            most += without * weight * self.full(1.0, &whole);
            room += (1.0 - without) * weight * self.full(1.0, &whole);
            all += weight;
        }
        // The mean of `inside` over a disc is a third.
        let area = std::f64::consts::PI * (change.radius * 1000.0).powi(2) / 3.0;
        Around {
            cover: cover / all,
            change,
            index,
            most: most / all * area,
            room: room / all * area,
        }
    }
}

/// The clouds round a place, for one change of them: each part of them is
/// counted as much as the change does there.
struct Around {
    cover: f64,
    /// The one that is there already, or a new one of nothing.
    change: Change,
    index: Option<usize>,
    /// m³ in the clouds there without it, and how much more those could have.
    most: f64,
    room: f64,
}

impl Around {
    /// m³ that it has added so far, below 0 what it has taken.
    fn moved(&self) -> f64 {
        self.change.amount
            * if self.change.amount < 0.0 {
                self.most
            } else {
                self.room
            }
    }

    /// The amount of the change that has added `water` m³.
    fn amount(&self, water: f64) -> f64 {
        let all = if water < 0.0 { self.most } else { self.room };
        if all <= 0.0 {
            0.0
        } else {
            (water / all).clamp(-1.0, 1.0)
        }
    }

    fn clouds(&self) -> Clouds {
        Clouds {
            cover: self.cover as f32,
            held: self.most + self.moved(),
            room: self.room - self.moved(),
        }
    }
}

/// How much a change does so far from its middle, as a share of its radius
/// (`changes::changed`).
fn inside(share: f64) -> f64 {
    (1.0 - share * share).max(0.0).powi(2)
}

/// Where the clouds round a place are looked at: how far from it as a share of
/// the radius, and which way.
const PLACES: [(f64, f64); 7] = {
    const THIRD: f64 = std::f64::consts::FRAC_PI_3;
    [
        (0.0, 0.0),
        (0.5, 0.0),
        (0.5, THIRD),
        (0.5, 2.0 * THIRD),
        (0.5, 3.0 * THIRD),
        (0.5, 4.0 * THIRD),
        (0.5, 5.0 * THIRD),
    ]
};

/// How much of the layer's height its clouds fill.
fn filled(weather: &weather::Weather) -> f64 {
    BILLOWS * f64::from(weather.tall())
}

/// The clouds over a place, for `pulsar_air`.
pub fn over(world: &World, place: DVec3, radius: f64) -> Option<Clouds> {
    seen(world, &Sky::over(world, place)?, place, radius)
}

fn seen(world: &World, sky: &Sky, place: DVec3, radius: f64) -> Option<Clouds> {
    let clouds = world.get::<CloudsInPlay>(sky.instance)?;
    Some(sky.around(clouds, place, radius.max(NARROWEST)).clouds())
}

/// What rains on a place, in metres a second, for `pulsar_air`.
pub fn rain(world: &World, place: DVec3) -> f64 {
    let rains = |sky: &Sky| sky.has_clouds() && (sky.rain > 0.0 || sky.weather.is_some());
    let Some(sky) = Sky::over(world, place).filter(rains) else {
        return 0.0;
    };
    if !sky.is_under(place) {
        // Over the clouds it does not rain.
        return 0.0;
    }
    // Before a game is played nothing carried the clouds or changed them.
    let none = CloudsInPlay::default();
    let clouds = world.get::<CloudsInPlay>(sky.instance).unwrap_or(&none);
    let (cover, whole, storms) = sky.with_storms(clouds, place);
    if let Some(weather) = &sky.weather {
        let up = sky.point(place).normalize();
        let covers = Some((cover, whole.around));
        let near = weather.near(up, sky.height(place), covers, storms);
        return f64::from(near.rain + near.snow);
    }
    let past = (cover - sky.rain_from) / (1.0 - sky.rain_from).max(1e-3);
    sky.rain * past.clamp(0.0, 1.0)
}

/// What rains on a place, each substance that does by its name, in metres a
/// second. A sky without a simulated weather rains `water`. A substance
/// without a name is `substance` and its place in the climate's list.
pub fn rain_by_substance(world: &World, place: DVec3) -> Vec<(String, f64)> {
    let all = rain(world, place);
    if all <= 0.0 {
        return Vec::new();
    }
    let Some(sky) = Sky::over(world, place) else {
        return Vec::new();
    };
    let Some(weather) = &sky.weather else {
        return vec![("water".into(), all)];
    };
    let shares = weather.shares(sky.point(place).normalize());
    let climate = climate::beside(world, sky.instance)
        .map_or_else(weather_sim::World::earth, ClimateComponent::world)
        .climate;
    let falls = climate.substances.iter().zip(shares).enumerate();
    falls
        .filter(|(_, (_, share))| *share > 0.0)
        .map(|(at, (substance, share))| {
            let name = if substance.name.is_empty() {
                format!("substance {}", at + 1)
            } else {
                substance.name.clone()
            };
            (name, all * share)
        })
        .collect()
}

/// What the drops of each substance of the sky `instance` look like.
fn looks(world: &World, instance: Entity) -> Vec<Drops> {
    let climate = climate::beside(world, instance)
        .map_or_else(weather_sim::World::earth, ClimateComponent::world)
        .climate;
    let looks = climate.substances.iter().map(|substance| {
        let drops = substance.drops;
        Drops {
            colour: Vec3::from_array(drops.colour.map(|v| v as f32)),
            size: drops.size as f32,
            speed: drops.speed as f32,
        }
    });
    looks.collect()
}

/// The drops of a rain in which each substance has its `shares`.
fn mixed(looks: &[Drops], shares: &[f64]) -> Drops {
    let mut all = 0.0;
    let mut sum = Drops {
        colour: Vec3::ZERO,
        size: 0.0,
        speed: 0.0,
    };
    for (look, share) in looks.iter().zip(shares) {
        let share = *share as f32;
        all += share;
        sum.colour += look.colour * share;
        sum.size += look.size * share;
        sum.speed += look.speed * share;
    }
    if all <= 0.0 {
        return looks.first().copied().unwrap_or_default();
    }
    Drops {
        colour: sum.colour / all,
        size: sum.size / all,
        speed: sum.speed / all,
    }
}

/// What the lightning of each substance of the sky `instance` is like.
pub(crate) fn lightnings(world: &World, instance: Entity) -> Vec<Lightning> {
    let climate = climate::beside(world, instance)
        .map_or_else(weather_sim::World::earth, ClimateComponent::world)
        .climate;
    let all = climate.substances.iter().map(|substance| substance.lightning);
    all.collect()
}

/// The colour of lightning where each substance has its `shares` of the rain.
/// One that flashes more often counts for more.
pub(crate) fn lightning_colour(all: &[Lightning], shares: &[f64]) -> [f32; 3] {
    let (mut sum, mut weights) = ([0.0; 3], 0.0);
    for (lightning, share) in all.iter().zip(shares) {
        let weight = share * lightning.amount.max(0.0);
        weights += weight;
        for (sum, part) in sum.iter_mut().zip(lightning.colour) {
            *sum += part * weight;
        }
    }
    let colour = if weights > 0.0 {
        sum.map(|sum| sum / weights)
    } else {
        // The rain here makes none: what flashes is of a storm nearby.
        let flashes = all.iter().find(|lightning| lightning.amount > 0.0);
        flashes.unwrap_or(&Lightning::WATER).colour
    };
    colour.map(|part| part as f32)
}

/// The simulated weather at each of `places`, for `pulsar_air`.
pub fn weather_at(world: &World, places: &[DVec3], into: &mut Vec<Option<Weather>>) {
    let skies: Vec<_> = Sky::all(world)
        .map(|sky| {
            let looks = looks(world, sky.instance);
            (sky, looks)
        })
        .collect();
    // Before a game is played nothing carried the clouds or changed them.
    let none = CloudsInPlay::default();
    into.extend(places.iter().map(|place| {
        let away = |sky: &Sky| sky.height(*place).abs();
        let nearest =
            |a: &&(Sky, Vec<Drops>), b: &&(Sky, Vec<Drops>)| away(&a.0).total_cmp(&away(&b.0));
        let (sky, looks) = skies.iter().min_by(nearest)?;
        let weather = sky.weather.as_ref()?;
        let up = sky.point(*place).normalize();
        let drops = mixed(looks, &weather.shares(up));
        if !sky.has_clouds() {
            let mut near = weather.near(up, sky.height(*place), None, None);
            near.wind = (sky.turn * near.wind.as_dvec3()).as_vec3();
            near.drops = drops;
            return Some(near);
        }
        let clouds = world.get::<CloudsInPlay>(sky.instance).unwrap_or(&none);
        let (cover, whole, storms) = sky.with_storms(clouds, *place);
        let covers = Some((cover, whole.around));
        let mut near = weather.near(up, sky.height(*place), covers, storms);
        near.wind = (sky.turn * near.wind.as_dvec3()).as_vec3();
        near.drops = drops;
        if !sky.is_under(*place) {
            (near.rain, near.snow, near.cover) = (0.0, 0.0, 0.0);
        }
        let open = sky.open_beside(&clouds.carried, *place);
        near.cover = (1.0 - (1.0 - f64::from(near.cover)) * open) as f32;
        Some(near)
    }));
}

/// Gives them water or takes some, for `pulsar_air`.
pub fn change(world: &mut World, place: DVec3, radius: f64, water: f64) -> f64 {
    Sky::over(world, place).map_or(0.0, |sky| moved(world, &sky, place, radius, water))
}

/// What a player's machine asks for moves nothing: the server's clouds are the
/// game's.
fn moved(world: &mut World, sky: &Sky, place: DVec3, radius: f64, water: f64) -> f64 {
    if !has_authority(world) {
        return 0.0;
    }
    let radius = radius.max(NARROWEST);
    let Some(mut clouds) = world.get_mut::<CloudsInPlay>(sky.instance) else {
        return 0.0;
    };
    let there = sky.around(&clouds, place, radius);
    let was = there.moved();
    let is = (was + water).clamp(-there.most, there.room);
    if is == was {
        return 0.0;
    }
    clouds.put(
        there.index,
        Change {
            amount: there.amount(is),
            ..there.change
        },
    );
    is - was
}

impl CloudsInPlay {
    /// The holes there are in the clouds from now on, in place of the ones before.
    /// The wind carries them, and they stay until the next call: what opens or closes
    /// is told anew every frame. They are this machine's picture, neither saved nor
    /// told to others. With the changes and storms, which go first, there are at most
    /// [`changes::MOST`] a sky: the last holes past that are not drawn.
    pub fn cut(&mut self, holes: Vec<Hole>) {
        self.changed |= !(holes.is_empty() && self.holes.is_empty());
        self.holes = holes;
    }

    /// The holes there are now.
    pub fn holes(&self) -> &[Hole] {
        &self.holes
    }

    /// A change in the place of the one at `index`, or a new one.
    fn put(&mut self, index: Option<usize>, new: Change) {
        self.changed = true;
        self.version += 1;
        if let Some(index) = index {
            self.changes[index] = new;
            return;
        }
        if self.changes.len() == changes::MOST {
            let least = |(_, a): &(usize, &Change), (_, b): &(usize, &Change)| {
                a.amount.abs().total_cmp(&b.amount.abs())
            };
            let least = self.changes.iter().enumerate().min_by(least);
            if let Some((index, _)) = least {
                self.changes.swap_remove(index);
            }
        }
        self.changes.push(new);
    }

    /// `seconds` later, in a wind of `velocity` m/s.
    fn go_on(&mut self, sky: &AtmosphereRow, velocity: DVec3, last: f64, seconds: f64) {
        let way = velocity * seconds * 0.001;
        self.carried.drift += way;
        let turn = f64::from(sky.cloud_evolution.max(0.0)) * seconds / weather::WEATHER_PERIOD_S;
        self.carried.phase = (self.carried.phase + turn).fract();
        for change in &mut self.changes {
            change.at += way;
            if last > 0.0 {
                let fades = (seconds / last).min(change.amount.abs());
                change.amount -= fades.copysign(change.amount);
            }
        }
        for hole in &mut self.holes {
            // Round the planet, as high as it was.
            hole.at = (hole.at + way).normalize_or(DVec3::Y) * hole.at.length();
        }
        self.changes.retain(|change| change.amount.abs() > 1e-3);
        self.since_word += seconds;
        self.since_picture += seconds;
    }

    /// What the passes are told, when there is something to tell. `towers` are the
    /// storms' at this moment, the nearest first.
    fn picture(
        &mut self,
        sky: u32,
        faded: bool,
        later: f32,
        towers: impl FnOnce(&Self) -> Vec<Change>,
    ) -> Option<CloudState> {
        let word = self.epoch == 0 || self.since_word >= TOLD_EVERY;
        // Back at 0 it is with another map, in this same frame.
        let on = later < self.later || later - self.later >= LATER_STEP;
        // The passes carry a hole straight on, and it goes round the planet.
        let goes = faded || !self.holes.is_empty();
        if !word && !self.changed && !on && !(goes && self.since_picture >= FADES_EVERY) {
            return None;
        }
        let towers = towers(self);
        self.stormy = !towers.is_empty();
        self.later = later;
        if word {
            self.word = self.carried;
            self.version += 1;
            self.epoch = self.epoch % 1_000_000 + 1;
            self.since_word = 0.0;
        }
        (self.changed, self.since_picture) = (false, 0.0);
        let mut rows = [CloudStateRow::default(); CloudState::ROWS as usize];
        rows[0] = CloudStateRow {
            at: self.word.drift.as_vec3().to_array(),
            amount: self.word.phase as f32,
            radius: later,
            sky,
            epoch: self.epoch,
            ..CloudStateRow::default()
        };
        // Where they were at the word: the passes carry them on from there.
        let since = self.carried.drift - self.word.drift;
        let own = self
            .changes
            .iter()
            .map(|change| (change.at, change.radius, change.amount, 0.0));
        let holes = self.holes.iter().map(|hole| {
            let tall = if hole.goes_on {
                changes::HOLE_GOES_ON
            } else {
                changes::HOLE
            };
            (hole.at, hole.radius, -hole.amount, f64::from(tall))
        });
        let towers = towers
            .iter()
            .map(|tower| (tower.at, tower.radius, 0.0, tower.amount));
        let all = own.chain(towers).chain(holes);
        for (row, (at, radius, amount, tall)) in rows[1..].iter_mut().zip(all) {
            *row = CloudStateRow {
                at: (at - since).as_vec3().to_array(),
                radius: radius as f32,
                amount: amount as f32,
                tall: tall as f32,
                sky,
                ..CloudStateRow::default()
            };
        }
        Some(CloudState(rows))
    }
}

/// The wind that carries `sky`'s clouds, m/s.
/// The wind of the clouds in the planet's axes (m/s). The level's blows in the
/// world; the sky's own is over the planet, and turns with it.
fn wind_of(sky: &AtmosphereComponent, level: Option<pulsar_air::Wind>, turn: DQuat) -> DVec3 {
    match level {
        Some(wind) if sky.cloud_use_global_wind => {
            turn.inverse() * wind.velocity.as_dvec3() * f64::from(weather::WIND_ALOFT)
        }
        _ => DVec3::from_array(sky.cloud_wind.map(f64::from)),
    }
}

/// The sky of the component on `instance`, for a script that asks about `place`.
fn asked(world: &World, instance: Entity, place: Vec3) -> Result<Sky, String> {
    if !place.is_finite() {
        return Err("the point is not a place".into());
    }
    let sky = world
        .get::<AtmosphereComponent>(instance)
        .ok_or("the object has no atmosphere")?;
    Sky::of(world, instance, sky)
        .filter(Sky::has_clouds)
        .ok_or_else(|| "the sky has no clouds".into())
}

/// Moves litres to the clouds over `place`, from them where it is negative.
fn move_litres(
    world: &mut World,
    instance: Entity,
    place: Vec3,
    radius: f32,
    litres: f64,
) -> Result<f64, String> {
    let sky = asked(world, instance, place)?;
    if !radius.is_finite() || !litres.is_finite() {
        return Err("the radius or the litres are not a number".into());
    }
    let (place, radius) = (place.as_dvec3(), f64::from(radius));
    Ok(1000.0 * moved(world, &sky, place, radius, litres * 0.001).abs())
}

#[component_methods]
impl AtmosphereComponent {
    /// How much of the sky the clouds hide `radius` metres around the place
    /// over `point`: 0 none of it, 1 all of it. None are there before the game
    /// is played.
    #[world_method(pure, category = "Clouds")]
    fn cloud_cover(world: &World, entity: Entity, point: Vec3, radius: f32) -> Result<f64, String> {
        let sky = asked(world, entity, point)?;
        let clouds = seen(world, &sky, point.as_dvec3(), f64::from(radius));
        Ok(clouds.map_or(0.0, |clouds| f64::from(clouds.cover)))
    }

    /// The litres of water in the clouds `radius` metres around the place over
    /// `point`.
    #[world_method(pure, category = "Clouds")]
    fn cloud_litres(
        world: &World,
        entity: Entity,
        point: Vec3,
        radius: f32,
    ) -> Result<f64, String> {
        let sky = asked(world, entity, point)?;
        let clouds = seen(world, &sky, point.as_dvec3(), f64::from(radius));
        Ok(clouds.map_or(0.0, |clouds| clouds.held * 1000.0))
    }

    /// How much rains on `point` now, in millimetres an hour. With a simulated
    /// weather that is what the weather says.
    #[world_method(pure, category = "Clouds")]
    fn rain_at(world: &World, entity: Entity, point: Vec3) -> Result<f64, String> {
        asked(world, entity, point)?;
        Ok(rain(world, point.as_dvec3()) * 3600.0 * 1000.0)
    }

    /// How much of the substance called `substance` rains on `point` now, in
    /// millimetres an hour: `water`, `methane`, `acid`, or what the climate
    /// calls one of its own.
    #[world_method(pure, category = "Clouds")]
    fn rain_of(
        world: &World,
        entity: Entity,
        point: Vec3,
        substance: String,
    ) -> Result<f64, String> {
        asked(world, entity, point)?;
        let falls = rain_by_substance(world, point.as_dvec3());
        let of = falls
            .iter()
            .filter(|(name, _)| name.eq_ignore_ascii_case(&substance));
        Ok(of.map(|(_, rain)| rain).sum::<f64>() * 3600.0 * 1000.0)
    }

    /// The name of what rains most on `point` now. Empty where nothing rains.
    #[world_method(pure, category = "Clouds")]
    fn falling(world: &World, entity: Entity, point: Vec3) -> Result<String, String> {
        asked(world, entity, point)?;
        let falls = rain_by_substance(world, point.as_dvec3());
        let most = falls.into_iter().max_by(|a, b| a.1.total_cmp(&b.1));
        Ok(most.map_or_else(String::new, |(name, _)| name))
    }

    /// Takes up to `litres` out of the clouds `radius` metres around the place
    /// over `point`: they thin there. Returns the litres they gave.
    #[world_method(category = "Clouds")]
    fn thin_clouds(
        world: &mut World,
        entity: Entity,
        point: Vec3,
        radius: f32,
        litres: f64,
    ) -> Result<f64, String> {
        move_litres(world, entity, point, radius, -litres.max(0.0))
    }

    /// Gives up to `litres` to the sky `radius` metres around the place over
    /// `point`: clouds grow there. Returns the litres they took.
    #[world_method(category = "Clouds")]
    fn seed_clouds(
        world: &mut World,
        entity: Entity,
        point: Vec3,
        radius: f32,
        litres: f64,
    ) -> Result<f64, String> {
        move_litres(world, entity, point, radius, litres.max(0.0))
    }
}

/// A sky has its clouds in play while the game does.
impl WorldActor for AtmosphereComponent {
    fn enabled(&self) -> bool {
        self.enabled && self.clouds_enabled
    }

    fn begin_play(world: &mut World, _cx: &mut ActorCx<'_>, instance: Entity) {
        let clouds = world.get::<Self>(instance).map(kept::begun);
        world.insert(instance, clouds.unwrap_or_default());
    }

    fn end_play(world: &mut World, cx: &mut ActorCx<'_>) {
        if let Some(instance) = cx.instance.filter(|instance| world.is_alive(*instance)) {
            world.remove::<CloudsInPlay>(instance);
            #[cfg(feature = "gpu")]
            {
                world.remove::<crate::CloudStateSource>(instance);
                world.remove::<crate::FlashSource>(instance);
            }
        }
    }
}

/// How far from the eye the storms are drawn, m: less and less towards there.
const STORMS_SEEN: f64 = 120_000.0;

/// The clouds of the storms that an eye at `eye` sees, the nearest first.
fn towers_seen(sky: &Sky, clouds: &CloudsInPlay, eye: DVec3) -> Vec<Change> {
    let Some(storms) = Storms::of(sky, clouds) else {
        return Vec::new();
    };
    let here = sky.point(eye);
    let mut towers = storms.towers(here.normalize(), STORMS_SEEN);
    let away = |tower: &Change| (tower.at.distance(here) - tower.radius) * 1000.0 / STORMS_SEEN;
    for tower in &mut towers {
        tower.amount *= (5.0 * (1.0 - away(tower))).clamp(0.0, 1.0);
    }
    towers.sort_by(|a, b| away(a).total_cmp(&away(b)));
    towers
}

/// Whether a preview left clouds in play in a level that is edited.
pub fn is_in_play(world: &World) -> bool {
    world.query::<&CloudsInPlay>().next().is_some()
}

/// The seconds that the clouds go on by in a frame of `delta` seconds, with the
/// skies that have clouds in play. None: they rest, as in a level that is
/// edited without a preview, which has no clouds in play.
fn frame_of(
    world: &mut World,
    scope: &pulsar_component_lifecycle::SessionScope,
    delta: f64,
) -> Option<f64> {
    if scope.kind().is_playing() {
        return Some(delta);
    }
    let preview = scope.resource::<pulsar_component_lifecycle::PreviewClock>();
    let skies: Vec<_> = world
        .query::<&AtmosphereComponent>()
        .map(|(sky, of)| {
            let has = world.get::<CloudsInPlay>(sky).is_some();
            (sky, has, of.enabled && of.clouds_enabled)
        })
        .collect();
    for (sky, has, clouded) in skies {
        if preview.is_some() && clouded {
            if !has {
                let kept = world.get::<AtmosphereComponent>(sky).map(kept::begun);
                world.insert(sky, kept.unwrap_or_default());
            }
        } else if has {
            world.remove::<CloudsInPlay>(sky);
            #[cfg(feature = "gpu")]
            world.remove::<crate::CloudStateSource>(sky);
        }
    }
    preview.map(|preview| delta * f64::from(preview.speed))
}

/// One frame: the clouds of every sky in play go on, on the game thread.
pub fn step(ctx: &mut SystemContext<'_>) {
    let delta = f64::from(ctx.delta_seconds);
    let scope = ctx.runtime.scope_mut();
    let Some(delta) = frame_of(ctx.world, scope, delta) else {
        return;
    };
    let eye = scope.resource::<pulsar_world_registry::ViewPose>();
    let eye = eye.map(|eye| DVec3::from_array(eye.position));
    let world = &mut *ctx.world;
    let level = pulsar_air::wind(world);
    let skies: Vec<_> = world
        .query::<&AtmosphereComponent>()
        .filter_map(|(instance, sky)| {
            let last = f64::from(sky.changed_clouds_minutes.max(0.0)) * 60.0;
            let of = Sky::of(world, instance, sky)?;
            let wind = wind_of(sky, level, of.turn);
            Some((of, wind, last))
        })
        .collect();
    for (sky, wind, last) in skies {
        let Some(mut clouds) = world.get_mut::<CloudsInPlay>(sky.instance) else {
            continue;
        };
        clouds.go_on(&sky.row, wind, last, delta);
        // Storms grow and go, and new ones come.
        let storms = sky.weather.is_some() && eye.is_some();
        let fades = storms || last > 0.0 && !clouds.changes.is_empty();
        let later = sky
            .weather
            .as_ref()
            .map_or(0.0, |weather| weather.regions().1);
        let picture = clouds.picture(sky.instance.index() + 1, fades, later, |clouds| {
            eye.map_or_else(Vec::new, |eye| towers_seen(&sky, clouds, eye))
        });
        drop(clouds);
        #[cfg(feature = "gpu")]
        if let Some(picture) = picture {
            world.insert(sky.instance, crate::CloudStateSource::of(&picture));
        }
        #[cfg(not(feature = "gpu"))]
        let _ = picture;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn none(_: &CloudsInPlay) -> Vec<Change> {
        Vec::new()
    }

    /// A level with a sky that is half covered, in play.
    fn sky_in_play() -> (World, Entity) {
        let mut world = World::default();
        let owner = world.spawn();
        let instance = world.spawn();
        world.insert(instance, attachments::ComponentOwner::new(owner, true));
        world.insert(
            instance,
            AtmosphereComponent {
                clouds_enabled: true,
                cloud_coverage: 0.5,
                ..AtmosphereComponent::default()
            },
        );
        world.insert(instance, CloudsInPlay::default());
        (world, instance)
    }

    /// A place with a good cloud over it.
    fn under_a_cloud(world: &World) -> DVec3 {
        (0..400)
            .map(|i| DVec3::new(f64::from(i % 20) * 1500.0, 2.0, f64::from(i / 20) * 1500.0))
            .max_by(|a, b| {
                let cover = |at| over(world, at, 500.0).unwrap().cover;
                cover(*a).total_cmp(&cover(*b))
            })
            .unwrap()
    }

    #[test]
    fn a_rain_of_two_looks_as_both_do_by_their_shares() {
        let water = Drops::default();
        let slow = Drops {
            colour: Vec3::ZERO,
            size: 3.0,
            speed: 0.5,
        };
        assert_eq!(mixed(&[water, slow], &[0.0, 1.0]), slow);
        let half = mixed(&[water, slow], &[0.5, 0.5]);
        assert_eq!((half.size, half.speed), (2.0, 0.75));
        assert_eq!(half.colour, Vec3::splat(0.5));
        // Where nothing falls it is the first's.
        assert_eq!(mixed(&[slow, water], &[0.0, 0.0]), slow);
    }

    #[test]
    fn lightning_is_coloured_by_what_flashes_where_it_is() {
        let water = Lightning::WATER;
        let red = Lightning {
            colour: [1.0, 0.0, 0.0],
            amount: 3.0,
        };
        let none = Lightning {
            amount: 0.0,
            ..red
        };
        assert_eq!(lightning_colour(&[water, red], &[0.0, 1.0]), [1.0, 0.0, 0.0]);
        // Of equal rain the one that flashes thrice as often weighs so.
        let [r, g, _] = lightning_colour(&[water, red], &[0.5, 0.5]);
        assert!((r - 0.9375).abs() < 1e-6 && (g - 0.21).abs() < 1e-6, "{r} {g}");
        // Where only one without lightning rains, a flash is another's.
        let blue = [0.75, 0.84, 1.0];
        assert_eq!(lightning_colour(&[none, water], &[1.0, 0.0]), blue);
    }

    #[test]
    fn a_cloud_has_as_much_less_as_it_gives() {
        let (mut world, _) = sky_in_play();
        let place = under_a_cloud(&world);
        let was = over(&world, place, 500.0).unwrap();
        assert!(was.cover > 0.8 && was.held > 10.0, "{was:?}");

        let took = -change(&mut world, place, 500.0, -0.25 * was.held);
        let close = |a: f64, b: f64| (a - b).abs() < 1e-9 * was.held;
        assert!(close(took, 0.25 * was.held));
        let is = over(&world, place, 500.0).unwrap();
        assert!(is.cover < was.cover - 0.1, "{was:?} {is:?}");
        assert!(close(is.held, was.held - took), "{was:?} {is:?}");

        // It has no more than it has, however often it is asked, and what it is
        // given back it has again.
        let more: f64 = (0..5).map(|_| change(&mut world, place, 500.0, -1e9)).sum();
        assert!(close(took - more, was.held), "{took} {more} of {was:?}");
        let left = over(&world, place, NARROWEST).unwrap();
        assert!(left.cover < 0.2, "{left:?}");
        let back = change(&mut world, place, 500.0, was.held);
        assert!(close(back, was.held));
        let again = over(&world, place, 500.0).unwrap();
        assert!((again.cover - was.cover).abs() < 1e-5, "{was:?} {again:?}");
        // Somewhere else nothing happened.
        let (far, untouched) = (place + DVec3::X * 3000.0, sky_in_play().0);
        assert_eq!(over(&world, far, 500.0), over(&untouched, far, 500.0));
    }

    #[test]
    fn a_clear_sky_that_is_given_water_has_a_cloud() {
        let (mut world, instance) = sky_in_play();
        world
            .get_mut::<AtmosphereComponent>(instance)
            .unwrap()
            .cloud_coverage = 0.05;
        let clear = (0..200)
            .map(|i| DVec3::new(f64::from(i) * 2000.0, 0.0, 0.0))
            .min_by(|a, b| {
                let cover = |at| over(&world, at, 800.0).unwrap().cover;
                cover(*a).total_cmp(&cover(*b))
            })
            .unwrap();
        let was = over(&world, clear, 800.0).unwrap();
        assert!(was.cover < 0.05 && was.room > 10.0, "{was:?}");
        let gave = change(&mut world, clear, 800.0, 0.9 * was.room);
        assert!(gave > 0.0);
        let is = over(&world, clear, 800.0).unwrap();
        assert!(is.cover > 0.4 && is.held > was.held, "{is:?}");
        assert_eq!(change(&mut world, clear, 800.0, 0.0), 0.0);
    }

    #[test]
    fn it_rains_under_thick_clouds_and_not_where_they_were_taken() {
        let (mut world, instance) = sky_in_play();
        let place = under_a_cloud(&world);
        assert_eq!(rain(&world, place), 0.0, "it never does by itself");
        world
            .get_mut::<AtmosphereComponent>(instance)
            .unwrap()
            .rain_mm_per_hour = 36.0;
        let heavy = rain(&world, place);
        assert!(heavy > 0.5e-5 && heavy <= 1.0001e-5, "{heavy} m/s");
        assert_eq!(rain(&world, place + DVec3::Y * 20_000.0), 0.0, "over them");
        change(&mut world, place, 500.0, -1e9);
        assert_eq!(rain(&world, place), 0.0);
    }

    /// Who stands on a planet with a clear sky is not under the clouds of another.
    #[test]
    fn a_place_has_the_sky_of_its_own_planet() {
        let (mut world, cloudy) = sky_in_play();
        let place = under_a_cloud(&world);
        world
            .get_mut::<AtmosphereComponent>(cloudy)
            .unwrap()
            .rain_mm_per_hour = 36.0;
        assert!(rain(&world, place) > 0.0 && over(&world, place, 500.0).is_some());
        // A smaller planet, whose ground falls off faster: 500 m in 10 km.
        let (owner, clear) = (world.spawn(), world.spawn());
        world.insert(clear, attachments::ComponentOwner::new(owner, true));
        world.insert(
            clear,
            AtmosphereComponent {
                planet_radius_km: 100.0,
                ..AtmosphereComponent::default()
            },
        );
        let place = DVec3::new(10_000.0, -500.0, 0.0);
        assert_eq!(Sky::over(&world, place).unwrap().instance, clear);
        assert_eq!(rain(&world, place), 0.0);
        assert!(over(&world, place, 500.0).is_none());
        assert!(asked(&world, clear, place.as_vec3()).is_err());
    }

    #[test]
    fn the_wind_takes_a_hole_along_and_it_closes() {
        let (mut world, instance) = sky_in_play();
        let place = under_a_cloud(&world);
        let was = over(&world, place, 500.0).unwrap();
        change(&mut world, place, 500.0, -was.held);
        let hole = over(&world, place, 500.0).unwrap();

        // 20 m/s for 100 s.
        let row = world.get::<AtmosphereComponent>(instance).unwrap().to_row();
        let mut clouds = world.get_mut::<CloudsInPlay>(instance).unwrap();
        for _ in 0..1000 {
            clouds.go_on(&row, DVec3::X * 20.0, 0.0, 0.1);
        }
        drop(clouds);
        let there = over(&world, place + DVec3::X * 2000.0, 500.0).unwrap();
        assert!(
            (there.cover - hole.cover).abs() < 0.02,
            "{hole:?} {there:?}"
        );

        let mut clouds = world.get_mut::<CloudsInPlay>(instance).unwrap();
        clouds.go_on(&row, DVec3::ZERO, 600.0, 300.0);
        assert!(clouds.changes.iter().all(|change| change.amount > -0.6));
        clouds.go_on(&row, DVec3::ZERO, 600.0, 301.0);
        assert!(clouds.changes.is_empty(), "closed again");
    }

    #[test]
    fn the_passes_are_told_where_the_clouds_were_at_the_last_word() {
        let row = AtmosphereComponent::default().to_row();
        let mut clouds = CloudsInPlay::default();
        let first = clouds.picture(3, false, 0.0, none).expect("the first word");
        assert_eq!((first.0[0].sky, first.0[0].epoch), (3, 1));
        assert!(clouds.picture(3, false, 0.0, none).is_none(), "nothing new");

        clouds.go_on(&row, DVec3::X * 100.0, 0.0, 5.0);
        let hole = Change {
            at: DVec3::new(7.0, 6361.0, 0.0),
            radius: 0.5,
            amount: -0.5,
        };
        clouds.put(None, hole);
        let told = clouds.picture(3, false, 0.0, none).expect("a change");
        assert_eq!(told.0[0], first.0[0], "the same word");
        // The passes carry it on by the 0.5 km since.
        assert!((told.0[1].at[0] - 6.5).abs() < 1e-3, "{:?}", told.0[1]);
        assert_eq!((told.0[1].epoch, told.0[1].sky), (0, 3));
        assert!(told.0[2..].iter().all(|row| row.sky == 0));

        clouds.go_on(&row, DVec3::X * 100.0, 0.0, 5.0);
        let word = clouds
            .picture(3, false, 0.0, none)
            .expect("ten seconds later")
            .0;
        assert_eq!((word[0].epoch, word[0].at[0]), (2, 1.0));
        assert!((word[1].at[0] - 7.5).abs() < 1e-3);
    }

    #[test]
    fn holes_are_told_at_once_where_the_wind_has_them_and_until_there_are_none() {
        let row = AtmosphereComponent::default().to_row();
        let mut clouds = CloudsInPlay::default();
        clouds.picture(3, false, 0.0, none);
        let hole = |x: f64, goes_on| Hole {
            at: DVec3::new(x, 6362.5, 0.0),
            radius: 0.1,
            amount: 0.8,
            goes_on,
        };
        clouds.cut(vec![hole(0.0, true), hole(0.2, false)]);
        let told = clouds.picture(3, false, 0.0, none).expect("two holes").0;
        assert_eq!(
            (told[1].tall, told[2].tall),
            (changes::HOLE_GOES_ON, changes::HOLE)
        );
        assert_eq!(
            (told[1].amount, told[1].at[1], told[1].sky),
            (-0.8, 6362.5, 3)
        );
        assert!(told[3..].iter().all(|row| row.sky == 0));
        assert!(clouds.picture(3, false, 0.0, none).is_none(), "nothing new");
        // Nobody else hears of them, and nothing was taken.
        assert!(clouds.changes.is_empty());

        clouds.go_on(&row, DVec3::X * 100.0, 600.0, 5.0);
        assert!((clouds.holes[0].at.x - 0.5).abs() < 1e-6 && clouds.holes[0].amount == 0.8);
        // Straight up from the ground too it stays as high as it was, and the passes
        // hear of that: they carry it straight on.
        clouds.go_on(&row, DVec3::Y * 100.0, 600.0, 5.0);
        assert!((clouds.holes[0].at.length() - 6362.5).abs() < 1e-6);
        let told = clouds.picture(3, false, 0.0, none).expect("carried").0;
        let since = clouds.carried.drift - clouds.word.drift;
        let there = DVec3::from(Vec3::from(told[1].at).as_dvec3()) + since;
        assert!((there.length() - 6362.5).abs() < 1e-3, "{there}");
        clouds.cut(Vec::new());
        let none_left = clouds.picture(3, false, 0.0, none).expect("they are gone");
        assert!(none_left.0[1..].iter().all(|row| row.sky == 0));
        clouds.cut(Vec::new());
        assert!(clouds.picture(3, false, 0.0, none).is_none(), "still none");
    }

    #[test]
    fn holes_leave_room_for_storms() {
        let mut clouds = CloudsInPlay::default();
        let at = DVec3::Y * 6362.5;
        let (radius, amount) = (0.1, 1.0);
        clouds.cut(vec![
            Hole {
                at,
                radius,
                amount,
                goes_on: true
            };
            changes::MOST
        ]);
        let storms = |_: &CloudsInPlay| vec![Change { at, radius, amount }; 5];
        let told = clouds.picture(3, false, 0.0, storms).expect("both").0;
        assert_eq!(told[1..].iter().filter(|row| row.tall > 0.0).count(), 5);
        assert_eq!(
            told[1..].iter().filter(|row| row.tall < 0.0).count(),
            changes::MOST - 5
        );
    }

    #[test]
    fn the_least_change_makes_room_for_a_new_one() {
        let mut clouds = CloudsInPlay::default();
        for i in 0..=changes::MOST {
            let change = Change {
                at: DVec3::X * i as f64 * 5.0,
                radius: 1.0,
                amount: -0.1 - 0.01 * i as f64,
            };
            clouds.put(None, change);
        }
        assert_eq!(clouds.changes.len(), changes::MOST);
        assert!(clouds.changes.iter().all(|change| change.at.x > 0.0));
    }
}
