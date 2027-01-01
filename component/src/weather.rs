//! The simulated weather of a planet ([`weather_sim`]) in a game and in the
//! editor.
//!
//! A sky that asks for it ([`AtmosphereComponent::weather_speed`]) has a
//! [`WeatherInPlay`] on its instance. One thread steps the weather of all skies
//! of a session. It keeps a step ahead: the clouds are always between two times
//! that are known, so neither the picture nor a game's question waits for it.
//!
//! In the editor the time stands still, and the clouds are those that a game
//! begins with. A server's weather is its players' ([`online`]).
//!
//! Over a planet of the level it knows the seas and the mountains ([`land`]).

mod kept;
mod land;
mod online;
pub use kept::before_save;
pub use online::{hear, news};

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use editor_task_queue::{ServiceDescription, ServiceHandle, TaskContext, ThreadRole};
use glam::{DVec2, DVec3, Vec2, Vec3};
use helio_pass_sky::weather_map::{Faces, Fine, Region, WeatherMap, shown};
use helio_pass_sky::{AtmosphereRow, MORE_DECKS};
use parking_lot::{Condvar, Mutex};
use pulsar_class::replication::has_authority;
use pulsar_component_lifecycle::PreviewClock;
use pulsar_component_lifecycle::SessionScope;
use pulsar_scene_model::attachments;
use pulsar_scene_model::hierarchy_transform::world_transform_of;
use pulsar_scene_model::object_ref::NamedObject;
use pulsar_scenedb::{Entity, World};
use pulsar_world_registry::SystemContext;
use weather_sim::{
    Day, Ground, Land, Pattern, SUBSTANCES, Source, Substance, Weather, World as Planet, around,
    at_hour,
};

use crate::{AtmosphereComponent, ClimateComponent, climate, clouds};
use land::{Below, Planets, Tops, Under};

/// Cells along a face: 209 km each on Earth.
const SIDE: usize = 48;
/// The weather settles in larger cells first.
const ROUGH_SIDE: usize = 16;
const DAY: f64 = 86_400.0;
/// Times that are ready: the one that is shown, and the next.
const READY: usize = 2;
/// How much faster the weather of a small planet goes at most.
const FASTEST: f64 = 300.0;
/// How much of an anomaly of 1 is in the share of the sky that is hidden
/// (`CLOUD_WEATHER_CONTRAST` of the clouds).
const CONTRAST: f64 = 2.0;
/// Of a cell that is said to have no cloud, the share that may have one.
const CLEAREST: f64 = 0.0025;

/// What the weather of a sky is made from.
#[derive(Clone, Debug, PartialEq)]
struct Asked {
    planet: Planet,
    seed: u64,
    /// How much of it shows: none on planets too small for a few storms.
    room: f64,
    /// How many decks of clouds the sky has. Each shows one of the climate's
    /// substances, in their order, and the last all that are left.
    decks: usize,
    /// The planet of the level that it blows over, if there is one.
    under: Option<Under>,
}

/// How many decks of clouds a sky has, up to the last that is there.
fn decks_of(row: &AtmosphereRow) -> usize {
    let is_there = |deck: &usize| row.has_deck(*deck);
    (0..=MORE_DECKS).rev().find(is_there).unwrap_or(0) + 1
}

/// The ground of a planet in the cells of the weather. None: it is the same all
/// over.
type Lands = Option<Arc<Land>>;

impl Asked {
    /// What `sky` asks for with the `climate` beside it, and how many seconds of
    /// its weather a second of the game is. None where its weather is not
    /// simulated.
    fn by(sky: &AtmosphereComponent, climate: Option<&ClimateComponent>) -> Option<(Self, f64)> {
        let speed = f64::from(sky.weather_speed);
        if !(speed > 0.0 && speed.is_finite() && sky.enabled) {
            return None;
        }
        let radius = f64::from(sky.planet_radius_km).max(1.0e-3) * 1000.0;
        let mut planet = climate.map_or_else(Planet::earth, ClimateComponent::world);
        // A small planet has a large one's weather, smaller and so faster: its
        // clouds go by at the speed of the wind.
        let larger = (planet.planet.radius / radius).max(1.0);
        planet.planet.radius = radius * larger;
        if climate.is_none() {
            // Earth's, as the sky's own settings change it. From one low to the
            // next there are two of their sizes.
            let share = |v: f32| f64::from(v.clamp(0.0, 1.0));
            let earth = &mut planet.climate;
            earth.storm_size = 2.0 * f64::from(sky.cloud_synoptic_km) * larger * 1000.0;
            earth.storminess = share(sky.cloud_storminess);
            earth.low_at_coldest = earth.low_at_warmest
                + (earth.low_at_coldest - earth.low_at_warmest) * share(sky.cloud_circulation);
        }
        planet.planet.axis = sky.cloud_pole.map(f64::from);
        if !sky.clouds_enabled {
            // Where nothing makes clouds nothing rains: a dry planet's wind, heat
            // and dust are left.
            let rises = |substance: &Substance| matches!(substance.source, Source::Rises(_));
            planet
                .climate
                .substances
                .retain(|substance| !rises(substance));
        }
        let planet = planet.sound();
        // None on planets too small for a few storms.
        let storm = 0.5 * planet.climate.storm_size;
        let room = ((planet.planet.radius / storm - 1.0) / 3.0).clamp(0.0, 1.0);
        if room == 0.0 {
            return None;
        }
        let asked = Self {
            planet,
            seed: u64::from(sky.cloud_seed),
            room: room * room * (3.0 - 2.0 * room),
            decks: decks_of(&sky.to_row()),
            under: None,
        };
        Some((asked, speed * larger.min(FASTEST)))
    }

    /// The hours that a `sun` in that direction makes.
    fn day(&self, sun: Option<[f64; 3]>) -> Option<Day> {
        Day::new(&self.planet.planet, &self.planet.climate, sun?)
    }

    /// Whether weather of `other` can go on as this one's. How warm the planet
    /// is and how deep its air may differ: it drifts there
    /// ([`Weather::drift_towards`]).
    fn goes_on(&self, other: &Self) -> bool {
        let ours = &self.planet.planet;
        let drifted = weather_sim::Planet {
            warmest: ours.warmest,
            warmer: ours.warmer,
            air: ours.air,
            ..other.planet.planet.clone()
        };
        *ours == drifted
            && self.planet.climate.substances.len() == other.planet.climate.substances.len()
            && self.seed == other.seed
    }

    /// Whether the ground is the same.
    fn has_ground_of(&self, other: &Self) -> bool {
        let ground = |asked: &Self| (asked.planet.ground, asked.planet.from_soil);
        self.under == other.under && ground(self) == ground(other)
    }

    /// The ground under it, with the `land` of its level.
    fn ground(&self, land: Lands) -> impl Fn([f64; 3]) -> Ground + use<> {
        let ground = self.planet.ground;
        move |up| land.as_ref().map_or(ground, |land| land.at(up))
    }

    /// The land that `tops` has for it.
    fn land(&self, tops: Option<&Tops>) -> Lands {
        let (under, planet) = (self.under.as_ref()?, &self.planet);
        let land = tops?.land(under, planet.ground, planet.from_soil)?;
        Some(Arc::new(land))
    }

    /// Weather that has gone on for a while.
    fn settled(&self, land: &Lands, stop: &dyn Fn() -> bool) -> Option<Weather> {
        let new = |side, land: Lands| {
            let Planet {
                planet, climate, ..
            } = self.planet.clone();
            Weather::new(side, planet, climate, self.seed, self.ground(land))
        };
        let wide = land.as_ref().and_then(|land| land.in_cells(ROUGH_SIDE));
        let mut rough = new(ROUGH_SIDE, wide.map(Arc::new));
        let seconds = rough.longest_step();
        let settles = self.planet.settles_days() * DAY;
        while rough.seconds < settles {
            if stop() {
                return None;
            }
            rough.step(seconds);
        }
        let mut weather = new(SIDE, land.clone());
        weather.go_on_from(&rough);
        weather.seconds = 0.0;
        Some(weather)
    }
}

/// The weather near the ground of a planet, where its height is 0.
#[derive(Clone, Copy, Debug, Default)]
struct Near {
    /// K.
    warmth: f32,
    damp: f32,
    /// How the hours of a day change that ([`weather_sim::Sky`]).
    each_degree: f32,
    mists: f32,
    swings: Vec2,
    /// m/s, in the world's axes.
    wind: Vec3,
    /// kg/m² an hour that fall as rain or snow. Dust that settles is no rain.
    wet: f32,
    /// How much of that each substance of the climate brings.
    falls: [f32; SUBSTANCES],
    /// How much of it storms bring, each a shower.
    showers: f32,
    /// Flashes of lightning an hour over each km².
    flashes: f32,
    /// Under which warmth what falls is snow, K.
    freezes: f32,
    /// kg/m² of dust in the air, what of the light it takes, how far up it
    /// reaches (m), and what an hour adds to it and what settles.
    dust: f32,
    dims: f32,
    reaches: f32,
    lifts: f32,
    settles: f32,
    /// The share of the ground that is soil, and what the weather left there.
    land: f32,
    soaked: f32,
    lies: f32,
}

impl Near {
    fn of(weather: &Weather, cell: usize, sky: &weather_sim::Sky) -> Self {
        let mut near = Self {
            damp: sky.damp as f32,
            each_degree: sky.each_degree as f32,
            mists: sky.mists as f32,
            swings: DVec2::from_array(sky.swings).as_vec2(),
            flashes: sky.flashes as f32,
            wind: DVec3::from_array(sky.wind[0]).as_vec3(),
            warmth: (sky.warmth + weather.planet.lapse() * weather.ground(cell).height.max(0.0))
                as f32,
            ..Self::default()
        };
        let (mut wet, mut showers, mut freezes) = (0.0, 0.0, 0.0);
        let substances = weather.climate.substances.iter().zip(&sky.decks);
        for (at, (substance, deck)) in substances.enumerate() {
            if let Source::Rises(_) = substance.source {
                near.falls[at] = deck.falls as f32;
                wet += deck.falls;
                showers += deck.falls * deck.showers;
                freezes += deck.falls * substance.freezes;
            } else {
                let dims = (deck.amount / substance.hides) as f32;
                near.dust += deck.amount as f32;
                near.dims += dims;
                near.reaches += dims * (deck.top - deck.base) as f32;
                near.lifts += deck.rises as f32;
                near.settles += deck.falls as f32;
            }
        }
        near.reaches /= near.dims.max(1.0e-12);
        let ground = weather.lies(cell);
        near.land = ground.land as f32;
        (near.soaked, near.lies) = (ground.wet as f32, ground.snow as f32);
        near.freezes = (freezes / wet.max(1.0e-12)) as f32;
        (near.wet, near.showers) = (wet as f32, showers as f32);
        near
    }

    /// So much of it, for a mean.
    fn part(self, part: f32) -> Self {
        Self {
            warmth: self.warmth * part,
            damp: self.damp * part,
            each_degree: self.each_degree * part,
            mists: self.mists * part,
            swings: self.swings * part,
            wind: self.wind * part,
            wet: self.wet * part,
            falls: self.falls.map(|falls| falls * part),
            showers: self.showers * part,
            flashes: self.flashes * part,
            // What rains more has more to say on it.
            freezes: self.freezes * self.wet * part,
            dust: self.dust * part,
            dims: self.dims * part,
            // What there is more of has more to say on it.
            reaches: self.reaches * self.dims * part,
            lifts: self.lifts * part,
            settles: self.settles * part,
            land: self.land * part,
            // The sea beside it says nothing of a coast.
            soaked: self.soaked * self.land * part,
            lies: self.lies * self.land * part,
        }
    }

    fn mean(parts: impl Iterator<Item = (Self, f32)>) -> Self {
        let mut all = Self::default();
        for (near, part) in parts {
            let near = near.part(part);
            all.warmth += near.warmth;
            all.damp += near.damp;
            all.each_degree += near.each_degree;
            all.mists += near.mists;
            all.swings += near.swings;
            all.wind += near.wind;
            all.wet += near.wet;
            for (all, near) in all.falls.iter_mut().zip(near.falls) {
                *all += near;
            }
            all.showers += near.showers;
            all.flashes += near.flashes;
            all.freezes += near.freezes;
            all.dust += near.dust;
            all.dims += near.dims;
            all.reaches += near.reaches;
            all.lifts += near.lifts;
            all.settles += near.settles;
            all.land += near.land;
            all.soaked += near.soaked;
            all.lies += near.lies;
        }
        all.freezes /= all.wet.max(1.0e-12);
        all.reaches /= all.dims.max(1.0e-12);
        all.soaked /= all.land.max(1.0e-12);
        all.lies /= all.land.max(1.0e-12);
        all
    }
}

/// The weather at one time.
struct Moment {
    /// How much of the clouds' finer patterns there is.
    room: f32,
    /// Seconds since it began.
    at: f64,
    regions: Vec<Region>,
    /// What the wind did to the clouds' finer patterns.
    patterns: [Pattern; 2],
    near: Vec<Near>,
    /// To begin there again ([`Weather::read`]).
    state: Arc<[u8]>,
}

impl Moment {
    /// The `weather` of a sky with so many `decks`, of which `room` shows.
    fn of(weather: &Weather, room: f64, decks: usize) -> Self {
        let cells = 0..weather.grid.cells();
        let skies: Vec<_> = cells.map(|cell| weather.sky(cell)).collect();
        // A deck for each substance, or for all that are left.
        let kinds = weather.climate.substances.len().clamp(1, SUBSTANCES);
        let last = decks.clamp(1, kinds) - 1;
        let shown_by = |deck: usize| deck..if deck == last { kinds } else { deck + 1 };
        let anomalies: Vec<_> = (0..=last)
            .map(|deck| anomalies(weather, &skies, room, shown_by(deck)))
            .collect();
        let region = |(cell, sky): (usize, &weather_sim::Sky)| {
            // The layer stands as what hides most of the sky in it does.
            let first = sky.decks[shown_by(0)]
                .iter()
                .copied()
                .reduce(|most, deck| if deck.cover > most.cover { deck } else { most })
                .unwrap_or_default();
            Region {
                anomalies: std::array::from_fn(|deck| anomalies[deck.min(last)][cell]),
                cirrus: (room * sky.high) as f32,
                regime: (0.5 + room * (first.form - 0.5)) as f32,
                open: (0.5 + room * (sky.open - 0.5)) as f32,
                lift: (room * first.lift) as f32,
            }
        };
        Self {
            room: room as f32,
            at: weather.seconds,
            regions: skies.iter().enumerate().map(region).collect(),
            patterns: weather.patterns().clone(),
            near: skies
                .iter()
                .enumerate()
                .map(|(cell, sky)| Near::of(weather, cell, sky))
                .collect(),
            state: weather.write().into(),
        }
    }
}

/// How much more of each cell than of the whole planet the clouds of `kinds` of
/// substances hide, as [`Region::anomalies`] has it.
fn anomalies(
    weather: &Weather,
    skies: &[weather_sim::Sky],
    room: f64,
    kinds: std::ops::Range<usize>,
) -> Vec<f32> {
    let odds = |sky: &weather_sim::Sky| {
        let clear = sky.decks[kinds.clone()].iter().map(|deck| 1.0 - deck.cover);
        let cover = 1.0 - clear.product::<f64>();
        let cover = cover.clamp(CLEAREST, 1.0 - CLEAREST);
        (cover / (1.0 - cover)).ln() / CONTRAST
    };
    let told: Vec<f64> = skies.iter().map(odds).collect();
    let mut soft = Vec::new();
    weather.grid.soften(&told, &mut soft);
    let areas = (0..skies.len()).map(|cell| weather.grid.area(cell));
    let odds: Vec<(f64, f64)> = soft.into_iter().zip(areas).collect();
    let mean = middle(&odds);
    let anomaly = |(odds, _): &(f64, f64)| (room * (odds - mean)) as f32;
    odds.iter().map(anomaly).collect()
}

/// What is as far from as much of the planet above it as below, as far as it
/// [`shown`]: the sky's own cover is the mean of all of it. Each value has the
/// area that it is of.
fn middle(values: &[(f64, f64)]) -> f64 {
    let ends = |(least, most): (f64, f64), (v, _): &(f64, f64)| (least.min(*v), most.max(*v));
    let (mut least, mut most) = values.iter().fold((f64::MAX, f64::MIN), ends);
    // To a thousandth of what there is.
    for _ in 0..10 {
        let half = 0.5 * (least + most);
        let over = |(v, area): &(f64, f64)| f64::from(shown((v - half) as f32)) * area;
        if values.iter().map(over).sum::<f64>() > 0.0 {
            least = half;
        } else {
            most = half;
        }
    }
    0.5 * (least + most)
}

/// The weather between two times.
struct Span {
    from: Arc<Moment>,
    to: Arc<Moment>,
    map: WeatherMap,
    /// K that the air is colder with each metre up.
    lapse: f32,
}

impl Span {
    /// How far `now` is from the first to the second, 0 to 1.
    fn later(&self, now: f64) -> f32 {
        ((now - self.from.at) / (self.to.at - self.from.at).max(1.0e-3)).clamp(0.0, 1.0) as f32
    }
}

/// The weather of one moment.
pub struct Seen {
    span: Arc<Span>,
    later: f32,
    day: Option<Day>,
    runs: f32,
    seed: u64,
    /// Seconds of the game since it began, in one that is played.
    clock: Option<f64>,
}

impl Seen {
    /// What everything random in it follows from.
    pub(crate) fn seed(&self) -> u64 {
        self.seed
    }

    /// Seconds of the game since the weather began, the same for all players. None
    /// where no game is played.
    pub(crate) fn clock(&self) -> Option<f64> {
        self.clock
    }

    /// Flashes of lightning an hour over each km² of the country towards `up` from
    /// the planet's centre.
    pub(crate) fn flashes(&self, up: DVec3) -> f64 {
        self.country(up, |near| near.flashes)
    }

    /// mm an hour that storms bring to the country towards `up`, as its mean.
    pub(crate) fn showers(&self, up: DVec3) -> f64 {
        self.country(up, |near| near.showers)
    }

    fn country(&self, up: DVec3, what: impl Fn(&Near) -> f32) -> f64 {
        let at = |of: &Moment, cell: usize| f64::from(what(&of.near[cell]));
        let later = f64::from(self.later);
        let (from, to) = (&self.span.from, &self.span.to);
        around(SIDE, up.to_array())
            .into_iter()
            .map(|(cell, part)| part * (at(from, cell) * (1.0 - later) + at(to, cell) * later))
            .sum()
    }

    /// How much of what falls towards `up` each substance of the climate
    /// brings, in their order: shares that add to 1, or all 0 where the
    /// weather has nothing falling.
    pub fn shares(&self, up: DVec3) -> [f64; SUBSTANCES] {
        let falls: [f64; SUBSTANCES] =
            std::array::from_fn(|at| self.country(up, |near| near.falls[at]));
        let all: f64 = falls.iter().sum();
        falls.map(|falls| if all > 0.0 { falls / all } else { 0.0 })
    }

    /// What the clouds are made from ([`helio_pass_sky::weather::over`]).
    pub fn regions(&self) -> (&WeatherMap, f32) {
        (&self.span.map, self.later)
    }

    /// The weather `height` metres over the planet's ground towards `up` from its
    /// centre, where the clouds hide a share of the sky, and another in the mean of
    /// the country round it (`covers`, none for a sky without clouds). `storms` is
    /// what rains there from storms (mm an hour): without them all of the rain is the
    /// clouds'.
    pub fn near(
        &self,
        up: DVec3,
        height: f64,
        covers: Option<(f64, f32)>,
        storms: Option<f64>,
    ) -> pulsar_air::weather::Weather {
        let (from, to) = (&self.span.from.near, &self.span.to.near);
        let near = Near::mean(
            around(SIDE, up.to_array())
                .into_iter()
                .flat_map(|(cell, part)| {
                    let part = part as f32;
                    [
                        (from[cell], part * (1.0 - self.later)),
                        (to[cell], part * self.later),
                    ]
                }),
        );
        // The hour is that of now, however long ago the weather was computed.
        let shares = self.day.map_or(0.0, |day| day.warmer(up.to_array()));
        let warmer = near.swings.as_dvec2() * shares;
        let (damp, mist) = at_hour(
            [near.damp, near.each_degree, near.mists].map(f64::from),
            warmer.to_array(),
            f64::from(near.wind.length()),
        );
        let day_warmth = near.warmth - self.span.lapse * height as f32;
        let warmth = day_warmth + warmer.x as f32;
        let snows = (0.5 * (near.freezes - warmth) + 0.5).clamp(0.0, 1.0);
        // Rain falls and dust is where the clouds are, as much under each share of
        // the sky that they hide: over the country it is what the weather has.
        let (cover, clouded) = covers.map_or((0.0, 1.0), |(cover, mean)| {
            (cover as f32, cover as f32 / mean.max(0.05))
        });
        // kg/m² of water are mm, and those of all else are taken as water.
        let wet = match storms {
            Some(storms) => (near.wet - near.showers).max(0.0) * clouded + storms as f32,
            None => near.wet * clouded,
        };
        let falls = wet * 0.001 / 3600.0;
        pulsar_air::weather::Weather {
            warmth: warmth.max(0.0),
            day_warmth: day_warmth.max(0.0),
            damp: damp as f32,
            mist: mist as f32,
            wind: near.wind,
            rain: falls * (1.0 - snows),
            snow: falls * snows,
            dust: near.dust * clouded,
            dims: near.dims * clouded,
            dust_reaches: near.reaches,
            lifts: near.lifts * clouded / 3600.0,
            settles: near.settles * clouded / 3600.0,
            cover,
            soaked: near.soaked,
            lies: near.lies,
            runs: self.runs,
            // Who knows the substances says how they look.
            drops: Default::default(),
        }
    }
}

/// What the game wants of one sky's weather, and what of it is ready.
struct Inbox {
    asked: Asked,
    /// Where the sun is now.
    day: Option<Day>,
    /// Where it begins, if not anew.
    begins: Option<Arc<[u8]>>,
    /// Another when it begins again: what was computed before is of no use.
    made: u32,
    ready: VecDeque<Arc<Span>>,
    /// Its planet is still being made, so it does not begin yet.
    waits: bool,
}

type Skies = BTreeMap<u64, Inbox>;

#[derive(Default)]
struct Shared {
    skies: Mutex<Skies>,
    wake: Condvar,
    stop: AtomicBool,
    /// How often any weather was begun: no two have the same.
    made: AtomicU32,
}

impl Shared {
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    /// Whether weather that was `made` for `sky` is still wanted.
    fn wants(&self, sky: u64, made: u32) -> bool {
        !self.stopped()
            && self
                .skies
                .lock()
                .get(&sky)
                .is_some_and(|inbox| inbox.made == made)
    }
}

/// A sky's weather on its thread.
struct Going {
    made: u32,
    weather: Weather,
    last: Arc<Moment>,
    /// What it asked for when the ground was laid under it, and whether that
    /// was the land of its level.
    over: (Asked, bool),
}

fn run(shared: &Shared, ctx: &TaskContext) {
    profiling::set_thread_name("Pulsar-Weather");
    ctx.set_phase("Simulating");
    let faces = Faces::new(SIDE);
    let mut going: BTreeMap<u64, Going> = BTreeMap::new();
    let mut tops: BTreeMap<u64, Tops> = BTreeMap::new();
    loop {
        // The one with the least ready.
        let (sky, asked, day, begins, made) = {
            let mut skies = shared.skies.lock();
            loop {
                if shared.stopped() {
                    return;
                }
                let wants = |(_, inbox): &(&u64, &Inbox)| !inbox.waits && inbox.ready.len() < READY;
                let least = skies.iter().filter(wants);
                if let Some((sky, inbox)) = least.min_by_key(|(_, inbox)| inbox.ready.len()) {
                    going.retain(|sky, _| skies.contains_key(sky));
                    tops.retain(|sky, _| skies.contains_key(sky));
                    let (asked, begins) = (inbox.asked.clone(), inbox.begins.clone());
                    break (*sky, asked, inbox.day, begins, inbox.made);
                }
                ctx.set_idle(true);
                shared.wake.wait(&mut skies);
                ctx.set_idle(false);
            }
        };
        let started = std::time::Instant::now();
        profiling::profile_scope!("Weather::Step");
        // What asks this is at work.
        let stop = || {
            ctx.heartbeat();
            !shared.wants(sky, made)
        };
        if let Some(under) = &asked.under
            && !tops.get(&sky).is_some_and(|tops| tops.are_of(under))
        {
            tops.remove(&sky);
            // One that can not tell has the ground of its climate.
            tops.extend(Tops::read(under, &stop).map(|read| (sky, read)));
            if stop() {
                continue;
            }
        }
        if going.get(&sky).is_none_or(|going| going.made != made) {
            let land = asked.land(tops.get(&sky));
            let begins = begins.as_deref().and_then(|bytes| {
                let Planet {
                    planet, climate, ..
                } = asked.planet.clone();
                let ground = asked.ground(land.clone());
                let weather = Weather::read(bytes, planet, climate, ground);
                weather.filter(|weather| weather.grid.side() == SIDE)
            });
            let Some(mut weather) = begins.or_else(|| asked.settled(&land, &stop)) else {
                continue;
            };
            // It rains from the first moment on.
            weather.day = day;
            weather.foresee();
            let last = Arc::new(Moment::of(&weather, asked.room, asked.decks));
            going.insert(
                sky,
                Going {
                    made,
                    weather,
                    last,
                    over: (asked.clone(), tops.contains_key(&sky)),
                },
            );
        }
        let Some(Going {
            weather,
            last,
            over,
            ..
        }) = going.get_mut(&sky)
        else {
            continue;
        };
        let has_land = tops.contains_key(&sky);
        if over.1 != has_land || !over.0.has_ground_of(&asked) {
            weather.lay(asked.ground(asked.land(tops.get(&sky))));
            *over = (asked.clone(), has_land);
        }
        weather.climate = asked.planet.climate;
        weather.day = day;
        let seconds = weather.longest_step();
        weather.drift_towards(&asked.planet.planet, seconds);
        weather.step(seconds);
        let from = std::mem::replace(last, Arc::new(Moment::of(weather, asked.room, asked.decks)));
        let fine = Fine {
            strength: [from.room, last.room],
            stirred: [&from.patterns, &last.patterns],
        };
        let regions = [&from.regions[..], &last.regions[..]];
        let span = Span {
            map: WeatherMap::new(&faces, regions, Some(&fine)),
            from,
            to: last.clone(),
            lapse: weather.planet.lapse() as f32,
        };
        if let Some(inbox) = shared.skies.lock().get_mut(&sky)
            && inbox.made == made
        {
            inbox.ready.push_back(Arc::new(span));
        }
        ctx.tick(started.elapsed());
    }
}

/// The direction from the `middle` of the planet of `sky` to the star that its
/// climate names. None without one.
fn sun_of(
    world: &World,
    sky: Entity,
    middle: Option<DVec3>,
    star: &mut NamedObject,
    seconds: f32,
) -> Option<[f64; 3]> {
    let name = &climate::beside(world, sky)?.star;
    let object = star.find(world, name, seconds)?;
    let place = DVec3::from_array(world_transform_of(world, object)?.position);
    (place - middle?).try_normalize().map(|to| to.to_array())
}

/// The weather of a session's skies. Its `Drop` joins the thread.
struct Service {
    shared: Arc<Shared>,
    thread: Option<ServiceHandle<()>>,
    /// What is under the skies.
    planets: Planets,
    /// The stars that their climates name, by sky.
    stars: HashMap<Entity, NamedObject>,
}

impl Service {
    fn start() -> Self {
        let shared = Arc::new(Shared::default());
        let worker = shared.clone();
        let thread = editor_task_queue::spawn_service(
            ServiceDescription::new(
                "Weather simulation",
                "weather",
                "Pulsar-Weather",
                ThreadRole::Service,
            )
            .owner("sky_plugin"),
            move |ctx| run(&worker, ctx),
        )
        .inspect_err(|error| tracing::error!("could not start the weather's thread: {error}"))
        .ok();
        Self {
            shared,
            thread,
            stars: HashMap::new(),
            planets: Planets::default(),
        }
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        // Under the lock, so that it is not missed.
        drop(self.shared.skies.lock());
        self.shared.wake.notify_all();
        if let Some(thread) = self.thread.take() {
            // A panic of its own is in its task's log.
            let _ = thread.join();
        }
    }
}

/// The simulated weather of a sky, on its component's instance. Never saved.
pub struct WeatherInPlay {
    shared: Arc<Shared>,
    key: u64,
    asked: Asked,
    /// Where the sun is. None without one, or where it makes no days.
    day: Option<Day>,
    /// How many seconds of it one of the game is meant to be, in one that is
    /// played.
    speed: f64,
    plays: bool,
    /// Seconds of its own since it began, and where it should be: later while
    /// a player's machine catches up with the server.
    now: f64,
    wanted: f64,
    /// Seconds of it that went by for each of the game's in the last frame: fewer
    /// than were asked for where this machine computes it no faster.
    runs: f32,
    /// None until the first of it is ready.
    shown: Option<Arc<Span>>,
    /// The first of its own is not ready yet.
    is_new: bool,
    /// It began again, and `shown` is of before that.
    waits: bool,
    online: online::Online,
}

impl WeatherInPlay {
    /// The weather of this moment. None until the first of it is ready.
    pub fn seen(&self) -> Option<Seen> {
        let span = self.shown.clone()?;
        let later = span.later(self.now);
        Some(Seen {
            span,
            later,
            day: self.day,
            runs: self.runs,
            seed: self.asked.seed,
            clock: self.plays.then_some(self.now / self.speed),
        })
    }

    /// Begins again, from `state` if there is one. What is shown stays until
    /// that is ready.
    fn begin(&mut self, asked: Asked, state: Option<Arc<[u8]>>) {
        let mut skies = self.shared.skies.lock();
        let inbox = skies.entry(self.key).or_insert_with(|| Inbox {
            asked: asked.clone(),
            day: self.day,
            begins: None,
            made: 0,
            ready: VecDeque::new(),
            waits: false,
        });
        inbox.asked = asked.clone();
        inbox.begins = state;
        inbox.made = self.shared.made.fetch_add(1, Ordering::Relaxed) + 1;
        inbox.ready.clear();
        self.waits = true;
        self.asked = asked;
        self.shared.wake.notify_all();
    }

    /// Before any of it is there: it is over another ground, and begins as it
    /// would have.
    fn begin_over(&mut self, asked: Asked) {
        let shared = self.shared.clone();
        let begins = |skies: &Skies| skies.get(&self.key)?.begins.clone();
        let begins = begins(&shared.skies.lock());
        self.begin(asked, begins);
    }

    /// Whether it is not to begin yet.
    fn wait(&self, waits: bool) {
        let mut skies = self.shared.skies.lock();
        if let Some(inbox) = skies
            .get_mut(&self.key)
            .filter(|inbox| inbox.waits != waits)
        {
            inbox.waits = waits;
            // What is under way is over no ground.
            inbox.made = self.shared.made.fetch_add(1, Ordering::Relaxed) + 1;
            inbox.ready.clear();
            self.shared.wake.notify_all();
        }
    }

    /// `seconds` of the weather later. What was too much for this machine is
    /// left out, or for later if it `catches_up`. True when it shows other
    /// cells than before.
    fn go_on(&mut self, seconds: f64, catches_up: bool) -> bool {
        self.wanted += seconds;
        let mut skies = self.shared.skies.lock();
        let Some(inbox) = skies.get_mut(&self.key) else {
            return false;
        };
        inbox.day = self.day;
        let mut other = false;
        // The first one stays until there is another to go on with.
        while let Some(first) = inbox.ready.front() {
            let shown = self.shown.as_ref();
            if shown.is_none_or(|shown| !Arc::ptr_eq(shown, first)) {
                self.shown = Some(first.clone());
                (self.is_new, self.waits, other) = (false, false, true);
            }
            if self.wanted < first.to.at || inbox.ready.len() < READY {
                break;
            }
            inbox.ready.pop_front();
            self.shared.wake.notify_all();
        }
        // No faster than it is computed.
        if let Some(shown) = self.shown.as_ref().filter(|_| !self.waits) {
            self.now = self.wanted.clamp(shown.from.at, shown.to.at);
            if !catches_up {
                self.wanted = self.now;
            }
        }
        other
    }
}

/// Whether a sky's weather is not ready yet.
pub fn is_coming(world: &World) -> bool {
    let mut skies = world.query::<&WeatherInPlay>();
    skies.any(|(_, weather)| weather.waits)
}

/// One frame of the weather of every sky that has one, on the game thread.
pub fn step(ctx: &mut SystemContext<'_>) {
    let scope = ctx.runtime.scope_mut();
    go_on(ctx.world, scope, f64::from(ctx.delta_seconds));
}

/// Whether the weather has work in a level that is edited: its first is not
/// ready, or it has run by the preview clock and is to go back once that stops.
pub fn is_at_work(world: &World) -> bool {
    let mut skies = world.query::<&WeatherInPlay>();
    skies.any(|(_, weather)| weather.waits || weather.plays)
}

fn go_on(world: &mut World, scope: &mut SessionScope, frame: f64) {
    let plays = scope.kind().is_playing();
    // In a level that is edited it goes on while somebody previews it.
    let preview = scope.resource::<PreviewClock>().filter(|_| !plays);
    let runs = plays || preview.is_some();
    let speed_up = preview.map_or(1.0, |preview| f64::from(preview.speed));
    let seconds = if runs { frame * speed_up } else { 0.0 };
    let had: Vec<Entity> = world
        .query::<&WeatherInPlay>()
        .map(|(sky, _)| sky)
        .collect();
    let asked: Vec<_> = world
        .query::<&AtmosphereComponent>()
        .filter(|(sky, _)| attachments::is_enabled(world, *sky))
        .filter_map(|(sky, of)| Some((sky, Asked::by(of, climate::beside(world, sky))?)))
        .collect();
    if had.is_empty() && asked.is_empty() {
        return;
    }
    profiling::profile_scope!("Weather::Frame");
    let Service {
        shared,
        planets,
        stars,
        ..
    } = scope.get_or_insert_with(Service::start);
    let shared = shared.clone();
    planets.look(world);
    for sky in had {
        if !asked.iter().any(|(of, _)| *of == sky) {
            forget(world, sky);
        }
    }
    let gone: Vec<u64> = {
        let skies = shared.skies.lock();
        let is_there = |key: &u64| asked.iter().any(|(sky, _)| sky.bits() == *key);
        skies.keys().copied().filter(|key| !is_there(key)).collect()
    };
    for key in gone {
        shared.skies.lock().remove(&key);
    }
    if asked.is_empty() {
        scope.remove_resource::<Service>();
        return;
    }
    let follows = plays && !has_authority(world);
    let level_sun = pulsar_air::sun::toward(world).map(|sun| sun.as_dvec3().to_array());
    stars.retain(|of, _| asked.iter().any(|(sky, _)| sky == of));
    for (sky, (mut asked, speed)) in asked {
        let around = world
            .get::<AtmosphereComponent>(sky)
            .map(|of| of.to_row())
            .and_then(|row| Some((clouds::middle(world, sky, &row)?, row.bottom_radius)));
        let below = around.map_or(Below::Nothing, |(middle, radius)| {
            planets.under(middle, f64::from(radius) * 1000.0)
        });
        let star = stars.entry(sky).or_default();
        let middle = around.map(|(middle, _)| middle);
        let sun = sun_of(world, sky, middle, star, seconds as f32).or(level_sun);
        // The weather is worked out in the planet's axes: its sun goes round as
        // it turns, and its ground stays where it is.
        let turn = world
            .get::<AtmosphereComponent>(sky)
            .map(|of| clouds::turned(world, sky, &of.to_row()))
            .unwrap_or_default();
        let sun = sun.map(|sun| (turn.inverse() * DVec3::from_array(sun)).to_array());
        let comes = matches!(below, Below::Coming);
        if let Below::Planet(under) = below {
            asked.under = Some(under.seen_from(turn));
        }
        let before = world.get::<WeatherInPlay>(sky);
        let is_ours = |weather: &&WeatherInPlay| Arc::ptr_eq(&weather.shared, &shared);
        let Some(ours) = before.filter(is_ours) else {
            // Until its first is ready there is what the editor showed.
            let shown = before
                .filter(|weather| weather.asked.goes_on(&asked))
                .and_then(|weather| weather.shown.clone());
            let kept = world
                .get::<AtmosphereComponent>(sky)
                .filter(|_| plays)
                .and_then(|sky| kept::begun(&sky.weather_kept));
            let mut weather = WeatherInPlay {
                shared: shared.clone(),
                key: sky.bits(),
                asked: asked.clone(),
                day: asked.day(sun),
                speed,
                plays: runs,
                now: 0.0,
                wanted: kept.as_ref().map_or(0.0, |kept| kept.now),
                runs: 0.0,
                shown,
                is_new: true,
                waits: true,
                online: online::Online::default(),
            };
            weather.begin(asked, kept.map(|kept| kept.state));
            weather.wait(comes);
            world.insert(sky, weather);
            continue;
        };
        if follows && let Some([warmest, warmer, air]) = ours.online.balance {
            let planet = &mut asked.planet.planet;
            (planet.warmest, planet.warmer, planet.air) = (warmest, warmer, air);
        }
        let day = asked.day(sun);
        if comes {
            // What was there goes on until it is.
            asked.under = ours.asked.under.clone();
        }
        let Some(mut weather) = world.get_mut::<WeatherInPlay>(sky) else {
            continue;
        };
        weather.day = match (day, &weather.day) {
            // In the editor it is set, and does not go.
            (Some(day), Some(was)) if runs => Some(day.after(was)),
            (day, _) => day,
        };
        weather.wait(comes && weather.is_new);
        if weather.plays && !runs {
            // The preview stopped: back to what a game begins with.
            weather.begin(asked.clone(), None);
            (weather.wanted, weather.now) = (0.0, 0.0);
        }
        if weather.asked != asked {
            let same_planet = match (&weather.asked.under, &asked.under) {
                (Some(was), Some(is)) => is.is_ground_of(was),
                (was, is) => was.is_none() && is.is_none(),
            };
            if weather.is_new && !same_planet && weather.asked.goes_on(&asked) {
                weather.begin_over(asked);
            } else if runs && weather.asked.goes_on(&asked) {
                if let Some(inbox) = shared.skies.lock().get_mut(&sky.bits()) {
                    inbox.asked = asked.clone();
                }
                weather.asked = asked;
            } else {
                weather.begin(asked, None);
                weather.wanted = 0.0;
            }
        }
        if follows {
            weather.follow();
        }
        (weather.speed, weather.plays) = (speed, runs);
        weather.online.age += seconds;
        let was = weather.now;
        let other = weather.go_on(seconds * speed, follows);
        let went = (weather.now - was).max(0.0);
        weather.runs = if seconds > 0.0 {
            (went / frame) as f32
        } else {
            0.0
        };
        #[cfg(feature = "gpu")]
        let map = weather
            .seen()
            .filter(|_| other)
            .map(|seen| seen.regions().0.clone());
        drop(weather);
        #[cfg(feature = "gpu")]
        if let Some(map) = map {
            world.insert(sky, crate::WeatherMapSource::of(&map));
        }
        #[cfg(not(feature = "gpu"))]
        let _ = other;
    }
}

fn forget(world: &mut World, sky: Entity) {
    world.remove::<WeatherInPlay>(sky);
    #[cfg(feature = "gpu")]
    world.remove::<crate::WeatherMapSource>(sky);
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use pulsar_component_lifecycle::SessionKind;

    use super::*;
    use crate::clouds::{self, CloudsInPlay};

    /// A level with a sky whose weather goes 1000 times as fast as real time.
    /// A planet that turns takes its weather with it: over where a place went
    /// to there is what was over it, and its wind has turned too.
    #[test]
    fn a_planet_takes_its_weather_round_as_it_turns() {
        use pulsar_scene_model::Transform;

        let ((mut world, sky), mut session) = (level(), scope(SessionKind::Standalone));
        let owner = attachments::owner_of(&world, sky).unwrap();
        world.insert(owner, Transform::default());
        world
            .get_mut::<AtmosphereComponent>(sky)
            .unwrap()
            .placement = crate::AtmospherePlacement::PlanetAtOwner;
        until(&mut world, &mut session, 0.0, |world| is_there(world, sky));
        // Round the planet's middle, which is the world's origin here.
        let radius = f64::from(AtmosphereComponent::default().planet_radius_km) * 1000.0;
        let places: Vec<DVec3> = places()
            .into_iter()
            .map(|place| (place + DVec3::Y * 6.36e6).normalize() * (radius + 10.0))
            .collect();
        let mut was = Vec::new();
        clouds::weather_at(&world, &places, &mut was);

        world
            .get_mut::<Transform>(owner)
            .unwrap()
            .get_mut()
            .rotation = [0.0, 90.0, 0.0];
        let turn = glam::DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2);
        go_on(&mut world, &mut session, 0.0);
        let went: Vec<DVec3> = places.iter().map(|place| turn * *place).collect();
        let mut is = Vec::new();
        clouds::weather_at(&world, &went, &mut is);
        for (was, is) in was.iter().zip(&is) {
            let (was, is) = (was.unwrap(), is.unwrap());
            assert!((was.cover - is.cover).abs() < 1e-3, "{was:?} {is:?}");
            assert!((was.rain - is.rain).abs() <= 1e-3 * was.rain);
            let wind = (turn * was.wind.as_dvec3()).as_vec3();
            assert!(wind.distance(is.wind) < 0.05, "{} {}", wind, is.wind);
        }
    }

    fn level() -> (World, Entity) {
        let mut world = World::default();
        let (owner, sky) = (world.spawn(), world.spawn());
        world.insert(sky, attachments::ComponentOwner::new(owner, true));
        world.insert(
            sky,
            AtmosphereComponent {
                clouds_enabled: true,
                cloud_coverage: 0.5,
                weather_speed: 1000.0,
                ..AtmosphereComponent::default()
            },
        );
        world.insert(sky, CloudsInPlay::default());
        (world, sky)
    }

    fn scope(kind: SessionKind) -> SessionScope {
        SessionScope::new(kind)
    }

    /// Frames of a game until `done`.
    fn until(
        world: &mut World,
        scope: &mut SessionScope,
        seconds: f64,
        done: impl Fn(&World) -> bool,
    ) {
        let began = Instant::now();
        while !done(world) {
            assert!(
                began.elapsed() < Duration::from_secs(60),
                "the weather does not come"
            );
            go_on(world, scope, seconds);
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn now(world: &World, sky: Entity) -> f64 {
        world
            .get::<WeatherInPlay>(sky)
            .map_or(-1.0, |weather| weather.now)
    }

    fn is_there(world: &World, sky: Entity) -> bool {
        world
            .get::<WeatherInPlay>(sky)
            .is_some_and(|weather| !weather.waits)
    }

    /// Where the weather has showers they are at few places and heavy, out of thick
    /// clouds, and one ends when the game takes its cloud.
    #[test]
    fn a_shower_falls_from_its_own_cloud() {
        let (mut world, sky) = level();
        let mut scope = scope(SessionKind::Standalone);
        until(&mut world, &mut scope, 0.02, |world| is_there(world, sky));
        let radius = f64::from(AtmosphereComponent::default().planet_radius_km) * 1000.0;
        let showers = |world: &World, place: &DVec3| {
            let weather = world
                .get::<WeatherInPlay>(sky)
                .and_then(WeatherInPlay::seen);
            weather.map_or(0.0, |weather| {
                weather.showers((*place + DVec3::Y * radius).normalize())
            })
        };
        let most = places()
            .into_iter()
            .max_by(|a, b| showers(&world, a).total_cmp(&showers(&world, b)))
            .unwrap();
        assert!(showers(&world, &most) > 0.1);
        let up = (most + DVec3::Y * radius).normalize();
        let (right, front) = up.any_orthonormal_pair();
        let country: Vec<DVec3> = (0..1600)
            .map(|i| [i % 40, i / 40].map(|i| (f64::from(i) - 19.5) * 6_000.0))
            .map(|[x, y]| {
                let at = up * radius + right * x + front * y;
                at.normalize() * (radius + 2.0) - DVec3::Y * radius
            })
            .collect();
        let mut all = Vec::new();
        clouds::weather_at(&world, &country, &mut all);
        let rain = |of: &pulsar_air::weather::Weather| f64::from(of.rain + of.snow) * 3.6e6;
        let all: Vec<_> = all.into_iter().flatten().collect();
        let heavy: Vec<_> = all.iter().filter(|here| rain(here) > 10.0).collect();
        let share = heavy.len() as f64 / all.len() as f64;
        println!("{share} of the country has heavy rain");
        assert!(share > 0.005 && share < 0.3, "{share}");
        let thick = heavy.iter().filter(|here| here.cover > 0.7).count();
        assert!(
            thick as f64 > 0.9 * heavy.len() as f64,
            "{thick} of {}",
            heavy.len()
        );

        let heaviest = (0..all.len())
            .max_by(|a, b| rain(&all[*a]).total_cmp(&rain(&all[*b])))
            .map(|i| country[i])
            .unwrap();
        let before = clouds::rain(&world, heaviest);
        assert!(clouds::change(&mut world, heaviest, 20_000.0, -1.0e15) < 0.0);
        let after = clouds::rain(&world, heaviest);
        assert!(after < 0.2 * before, "{before}, then {after}");
    }

    /// Where the weather has the most lightning there are flashes, as many as it
    /// says and the same for whoever asks, and none while it stands still.
    #[test]
    fn a_storm_of_the_weather_has_lightning() {
        use pulsar_air::lightning::Flash;
        let (mut world, sky) = level();
        let mut scope = scope(SessionKind::Standalone);
        until(&mut world, &mut scope, 0.02, |world| is_there(world, sky));
        // Slow enough that it is the same weather all the time.
        if let Some(mut of) = world.get_mut::<AtmosphereComponent>(sky) {
            of.weather_speed = 1.0;
        }
        let radius = f64::from(AtmosphereComponent::default().planet_radius_km) * 1000.0;
        let up = |place: &DVec3| (*place + DVec3::Y * radius).normalize();
        let often = |world: &World, place: &DVec3| {
            let weather = world
                .get::<WeatherInPlay>(sky)
                .and_then(WeatherInPlay::seen);
            weather.map_or(0.0, |weather| weather.flashes(up(place)))
        };
        let mut stormy = places();
        stormy.sort_by(|a, b| often(&world, b).total_cmp(&often(&world, a)));
        stormy.truncate(10);
        let (reach, seconds) = (300_000.0, 60.0);
        let seen = |world: &World, from: DVec3| {
            let mut flashes: Vec<Flash> = Vec::new();
            crate::lightning::around(world, from, reach, 0.0..seconds as f32, &mut flashes);
            flashes
        };
        let (mut new, mut meant) = (0, 0.0);
        for _ in 0..8 {
            // The next hour of it may not be there yet.
            let was = now(&world, sky);
            until(&mut world, &mut scope, seconds, |world| {
                now(world, sky) > was
            });
            for place in &stormy {
                new += seen(&world, *place).len();
                let km2 = std::f64::consts::PI * (reach * 0.001).powi(2);
                meant += often(&world, place) * km2 * seconds / 3600.0;
            }
        }
        // Some 50 storms, and the weather is not the same all over such a country.
        println!("{new} flashes of {meant}");
        let share = f64::from(new as u32) / meant;
        assert!((0.4..2.5).contains(&share), "{new} of {meant}");
        let place = stormy[0];
        let beside = place + DVec3::X * 1000.0;
        let (ours, theirs) = (seen(&world, place), seen(&world, beside));
        let far = |flash: &&Flash| flash.at.distance(place) < reach - 1000.0;
        assert!(ours.iter().filter(far).all(|flash| theirs.contains(flash)));
        let mut editor = SessionScope::new(SessionKind::Editor);
        go_on(&mut world, &mut editor, seconds);
        assert!(seen(&world, place).is_empty(), "nobody plays");
    }

    /// A flash that meets the ground is told of once, where it does so, and lights
    /// the ground there until it is over.
    #[test]
    fn a_strike_is_told_of_and_lights_the_ground() {
        use crate::lightning;
        use pulsar_air::lightning::Flash;
        use pulsar_events::gamma::DynValue;
        let (mut world, sky) = level();
        let mut scope = scope(SessionKind::Standalone);
        until(&mut world, &mut scope, 0.02, |world| is_there(world, sky));
        if let Some(mut of) = world.get_mut::<AtmosphereComponent>(sky) {
            of.weather_speed = 1.0;
        }
        let radius = f64::from(AtmosphereComponent::default().planet_radius_km) * 1000.0;
        let often = |place: &DVec3| {
            let weather = world
                .get::<WeatherInPlay>(sky)
                .and_then(WeatherInPlay::seen);
            weather.map_or(0.0, |weather| {
                weather.flashes((*place + DVec3::Y * radius).normalize())
            })
        };
        let stormy = places()
            .into_iter()
            .max_by(|a, b| often(a).total_cmp(&often(b)))
            .expect("places");
        const FRAME: f64 = 0.05;
        let new = |world: &World, from: DVec3, reach: f64| {
            let mut flashes: Vec<Flash> = Vec::new();
            lightning::around(world, from, reach, 0.0..FRAME as f32, &mut flashes);
            flashes.into_iter().find(|flash| flash.ground.is_some())
        };
        let mut strike = None;
        for _ in 0..20_000 {
            lightning::tell(&mut world, &mut scope);
            go_on(&mut world, &mut scope, FRAME);
            strike = new(&world, stormy, 300_000.0);
            if strike.is_some() {
                break;
            }
        }
        let strike = strike.expect("a strike in a quarter of an hour of storms");
        let ground = strike.ground.expect("one that meets the ground");
        let told = |world: &World| {
            let outbox = world.get::<pulsar_world_registry::ComponentEventOutbox>(sky);
            outbox.map_or(Vec::new(), |outbox| outbox.events.clone())
        };
        let before = told(&world).len();
        // Somebody plays where it strikes.
        world.set_asset_focus(ground.to_array());
        for _ in 0..3 {
            lightning::tell(&mut world, &mut scope);
        }
        let events = told(&world);
        assert_eq!(events.len(), before + 1, "{:?}", events.len());
        let event = &events[before];
        assert_eq!(event.name, lightning::STRUCK);
        let says = [ground.x, ground.y, ground.z, f64::from(strike.strength)];
        assert_eq!(event.fields, says.map(DynValue::F64));

        #[cfg(feature = "gpu")]
        {
            scope.insert_resource(pulsar_world_registry::ViewPose {
                position: ground.to_array(),
                forward: [0.0, 0.0, -1.0],
                up: [0.0, 1.0, 0.0],
            });
            let lamps = |world: &World| -> Vec<(DVec3, f32)> {
                let lamps = world.query::<&helio_light_api::LiveLight>();
                let lit = lamps.filter(|(_, live)| live.intensity[2] > 0.0);
                lit.filter_map(|(lamp, live)| {
                    let at = DVec3::from_array(
                        world
                            .get::<pulsar_scene_model::Transform>(lamp)?
                            .load()
                            .position,
                    );
                    Some((at, live.intensity[2]))
                })
                .collect()
            };
            lightning::draw(&mut world, &mut scope);
            let near = |(at, light): &(DVec3, f32)| {
                *light > 1.0e4 && at.distance(ground) < strike.at.distance(ground)
            };
            assert!(lamps(&world).iter().any(near), "{:?}", lamps(&world));
            assert!(world.get::<crate::FlashSource>(sky).is_some());
            // It is over, and no other comes near in the next frames.
            for _ in 0..25 {
                go_on(&mut world, &mut scope, FRAME);
                lightning::draw(&mut world, &mut scope);
            }
            assert!(!lamps(&world).iter().any(near), "{:?}", lamps(&world));
            lightning::put_out(&mut world);
            assert_eq!(world.query::<&helio_light_api::LiveLight>().count(), 0);
        }
    }

    /// Places all over the ground of a planet that touches the world's origin.
    fn places() -> Vec<DVec3> {
        let radius = f64::from(AtmosphereComponent::default().planet_radius_km) * 1000.0;
        (0..300)
            .map(|i| {
                let (y, a) = ((f64::from(i) + 0.5) / 150.0 - 1.0, f64::from(i) * 2.399_963);
                let across = (1.0 - y * y).sqrt();
                let up = DVec3::new(across * a.cos(), y, across * a.sin());
                up * radius - DVec3::Y * radius
            })
            .collect()
    }

    fn covers(world: &World) -> Vec<f32> {
        let cover = |at: &DVec3| clouds::over(world, *at, 500.0).unwrap().cover;
        places().iter().map(cover).collect()
    }

    fn off(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum::<f32>() / a.len() as f32
    }

    #[test]
    fn the_clouds_are_where_the_weather_has_them_and_it_rains_there() {
        let ((mut world, sky), mut scope) = (level(), scope(SessionKind::Headless));
        let painted = covers(&world);
        until(&mut world, &mut scope, 0.0, |world| is_there(world, sky));
        let begins = covers(&world);
        assert!(off(&painted, &begins) > 0.1);
        let mean = begins.iter().sum::<f32>() / begins.len() as f32;
        assert!((mean - 0.5).abs() < 0.12, "{mean} of the sky");

        // Ten hours of it are 36 seconds here.
        until(&mut world, &mut scope, 0.05, |world| {
            now(world, sky) > 36_000.0
        });
        assert!(off(&begins, &covers(&world)) > 0.05);
        let rain: Vec<_> = places()
            .iter()
            .map(|at| clouds::rain(&world, *at) * 3.6e6)
            .collect();
        let wet = rain.iter().filter(|rain| **rain > 0.1).count();
        assert!((3..200).contains(&wet), "it rains at {wet} of 300 places");
        assert!(rain.iter().all(|rain| *rain < 60.0), "{rain:?} mm an hour");

        world
            .get_mut::<AtmosphereComponent>(sky)
            .unwrap()
            .weather_speed = 0.0;
        go_on(&mut world, &mut scope, 0.05);
        assert_eq!(covers(&world), painted);
        assert_eq!(scope.resource_count(), 0, "its thread is gone");
    }

    /// It is cold at the poles and up high, the wind goes along the ground, and
    /// what falls is the clouds' rain.
    #[test]
    fn a_place_has_its_weather() {
        let ((mut world, sky), mut session) = (level(), scope(SessionKind::Standalone));
        let mut all = Vec::new();
        clouds::weather_at(&world, &places(), &mut all);
        assert!(all.iter().all(Option::is_none), "not before there is one");
        until(&mut world, &mut session, 0.0, |world| is_there(world, sky));
        let (places, radius) = (places(), 6.36e6);
        all.clear();
        clouds::weather_at(&world, &places, &mut all);
        let centre = DVec3::Y * -radius;
        let pole = Vec3::from_array(AtmosphereComponent::default().cloud_pole).normalize();
        let (mut poles, mut equator) = (Vec::new(), Vec::new());
        for (place, near) in places.iter().zip(&all) {
            let near = near.expect("weather all over");
            let up = (*place - centre).normalize();
            let falls = clouds::rain(&world, *place) as f32;
            assert!((near.rain + near.snow - falls).abs() <= 1e-3 * falls);
            assert!(near.wind.dot(up.as_vec3()).abs() < 1.0, "{}", near.wind);
            assert!(near.wind.length() < 40.0, "{}", near.wind);
            assert_eq!((near.dust, near.settles), (0.0, 0.0));
            assert!(near.snow == 0.0 || near.warmth < 274.5, "{near:?}");
            let latitude = up.as_vec3().dot(pole).abs();
            if latitude > 0.9 {
                poles.push(near.warmth);
            } else if latitude < 0.2 {
                equator.push(near.warmth);
            }
        }
        let mean = |of: &[f32]| of.iter().sum::<f32>() / of.len() as f32;
        let colder = mean(&equator) - mean(&poles);
        assert!(colder > 15.0, "{colder}");
        // Up a mountain of 4 km, and over the clouds.
        let up = |i: usize, m: f64| places[i] + (places[i] - centre).normalize() * m;
        let mut high = Vec::new();
        clouds::weather_at(
            &world,
            &[places[150], up(150, 4000.0), up(150, 3.0e4)],
            &mut high,
        );
        let [ground, mountain, above] = [0, 1, 2].map(|i| high[i].unwrap());
        let colder = ground.warmth - mountain.warmth;
        assert!((20.0..32.0).contains(&colder), "{colder}");
        assert_eq!((above.rain, above.snow, above.cover), (0.0, 0.0, 0.0));

        // 1000 seconds of it go by in one, on a planet a little smaller than its
        // Earth a little more, and none while the game stands still.
        assert_eq!(ground.runs, 0.0);
        go_on(&mut world, &mut session, 0.01);
        let runs = runs_at(&world, places[150]);
        assert!((runs - 1000.0 * 6371.0 / 6360.0).abs() < 0.1, "{runs}");
    }

    fn runs_at(world: &World, place: DVec3) -> f32 {
        let mut near = Vec::new();
        clouds::weather_at(world, &[place], &mut near);
        near[0].expect("weather").runs
    }

    /// A game starts under the clouds that the editor showed, and has them until its
    /// own weather is ready. Somebody waits for it only that long.
    #[test]
    fn a_game_starts_under_the_clouds_of_the_editor() {
        let ((mut world, sky), mut editor) = (level(), scope(SessionKind::Editor));
        go_on(&mut world, &mut editor, 0.0);
        assert!(is_coming(&world));
        until(&mut world, &mut editor, 0.0, |world| is_there(world, sky));
        let edited = covers(&world);
        assert!(!is_coming(&world));

        let mut game = scope(SessionKind::PlayInEditor);
        go_on(&mut world, &mut game, 0.01);
        assert!(!is_there(&world, sky));
        // But for the towers of its storms, which are there while time goes by.
        assert!(off(&edited, &covers(&world)) < 0.001);
        until(&mut world, &mut game, 0.0, |world| is_there(world, sky));
        assert!(off(&edited, &covers(&world)) < 0.01);
    }

    /// The climate of a game that runs changes, and its weather goes over into the new one: from
    /// frame to frame nothing changes faster than it does by itself.
    #[test]
    fn another_climate_comes_without_a_jump() {
        let ((mut world, sky), mut session) = (level(), scope(SessionKind::Headless));
        let ((mut same, sky_same), mut other) = (level(), scope(SessionKind::Headless));
        until(&mut world, &mut session, 0.0, |world| is_there(world, sky));
        until(&mut same, &mut other, 0.0, |world| {
            is_there(world, sky_same)
        });
        // What is shown: clouds, rain (mm an hour), wind (m/s) and warmth (K).
        let shown = |world: &World| -> Vec<[f32; 4]> {
            let mut near = Vec::new();
            clouds::weather_at(world, &places(), &mut near);
            let near = near.into_iter().map(|near| near.expect("weather"));
            near.map(|n| {
                let falls = (n.rain + n.snow) * 3.6e6;
                [n.cover, falls, n.wind.length(), n.warmth]
            })
            .collect()
        };
        // The most that a frame of 20 seconds changed at any place, over `hours`.
        let most = |world: &mut World, session: &mut SessionScope, sky, hours: f64| {
            let (mut most, mut was) = ([0.0f32; 4], shown(world));
            let ends = now(world, sky) + hours * 3600.0;
            while now(world, sky) < ends {
                let before = now(world, sky);
                until(world, session, 0.02, |world| now(world, sky) > before);
                let is = shown(world);
                for (is, was) in is.iter().zip(&was) {
                    for (most, (is, was)) in most.iter_mut().zip(is.iter().zip(was)) {
                        *most = most.max((is - was).abs());
                    }
                }
                was = is;
            }
            most
        };
        let before = most(&mut world, &mut session, sky, 3.0);
        let then = now(&world, sky);
        until(&mut same, &mut other, 0.05, |world| {
            now(world, sky_same) > then
        });
        {
            let mut sky = world.get_mut::<AtmosphereComponent>(sky).unwrap();
            sky.cloud_storminess = 0.0;
            sky.cloud_circulation = 0.0;
            sky.cloud_synoptic_km *= 0.6;
        }
        let changed = most(&mut world, &mut session, sky, 1.0);
        assert!(is_there(&world, sky), "it did not begin again");
        let after = most(&mut same, &mut other, sky_same, 1.0);
        let mut by_itself: [f32; 4] = std::array::from_fn(|i| before[i].max(after[i]));
        // Few places have a storm in that time. The heaviest there is comes and goes
        // by this much rain in 20 seconds (`storms`).
        by_itself[1] = by_itself[1].max(1.6);
        println!("{changed:?} a frame, {by_itself:?} by itself");
        for (changed, by_itself) in changed.iter().zip(by_itself) {
            assert!(*changed < 2.0 * by_itself, "{changed} after {by_itself}");
        }
        let off = off(&covers(&world), &covers(&same));
        assert!(off > 0.01, "{off}: another climate has other weather");
    }

    /// Without clouds nothing rains, but the wind blows, it is warmer at one place
    /// than at another, and what the wind lifts is in the air.
    #[test]
    fn a_sky_without_clouds_has_the_weather_of_a_dry_planet() {
        let ((mut world, sky), mut session) = (level(), scope(SessionKind::Standalone));
        world
            .get_mut::<AtmosphereComponent>(sky)
            .unwrap()
            .clouds_enabled = false;
        world.remove::<CloudsInPlay>(sky);
        let look = |world: &mut World, session: &mut SessionScope| {
            until(world, session, 0.0, |world| is_there(world, sky));
            let mut all = Vec::new();
            clouds::weather_at(world, &places(), &mut all);
            let all: Vec<_> = all.into_iter().flatten().collect();
            assert_eq!(all.len(), places().len());
            for near in &all {
                assert_eq!((near.rain, near.snow, near.cover), (0.0, 0.0, 0.0));
                assert_eq!((near.soaked, near.lies), (0.0, 0.0), "{near:?}");
            }
            all
        };
        let all = look(&mut world, &mut session);
        let most = |of: &dyn Fn(&pulsar_air::weather::Weather) -> f32| {
            all.iter().map(of).fold(f32::MIN, f32::max)
        };
        assert!(most(&|near| near.wind.length()) > 5.0);
        assert!(most(&|near| near.warmth) + most(&|near| -near.warmth) > 5.0);
        assert!(places().iter().all(|at| clouds::rain(&world, *at) == 0.0));

        make_desert(&mut world, sky);
        go_on(&mut world, &mut session, 0.0);
        assert!(!is_there(&world, sky), "another weather");
        let dusty = look(&mut world, &mut session);
        assert!(dusty.iter().any(|near| near.dims > 0.05));
    }

    fn make_desert(world: &mut World, sky: Entity) {
        let owner = attachments::owner_of(world, sky).unwrap();
        let mut desert = ClimateComponent {
            kind: crate::ClimateKind::Desert,
            ..ClimateComponent::default()
        };
        desert.take_numbers();
        let climate = world.spawn();
        world.insert(climate, attachments::ComponentOwner::new(owner, true));
        world.insert(climate, desert);
        world.insert(owner, attachments::ComponentAttachments(vec![sky, climate]));
    }

    /// A dust storm has an edge where its cloud has one, and over the planet there
    /// is as much dust as the weather lifted.
    #[test]
    fn dust_is_where_its_clouds_are() {
        let ((mut world, sky), mut session) = (level(), scope(SessionKind::Editor));
        make_desert(&mut world, sky);
        until(&mut world, &mut session, 0.0, |world| is_there(world, sky));
        let mut all = Vec::new();
        clouds::weather_at(&world, &places(), &mut all);
        let all: Vec<_> = all.into_iter().flatten().collect();
        let mean = |of: &dyn Fn(&pulsar_air::weather::Weather) -> f32| {
            all.iter().map(of).sum::<f32>() / all.len() as f32
        };
        let clear = all.iter().filter(|near| near.cover < 0.02);
        for near in clear {
            assert!(near.dims < 0.2, "{near:?}");
        }
        let seen = world.get_mut::<WeatherInPlay>(sky).unwrap().seen().unwrap();
        let near = &seen.span.from.near;
        let lifted = near.iter().map(|near| near.dims).sum::<f32>() / near.len() as f32;
        let there = mean(&|near| near.dims);
        println!(
            "{there} of {lifted}, under {} of clouds",
            mean(&|near| near.cover)
        );
        assert!(
            (0.8..1.25).contains(&(there / lifted)),
            "{there} of {lifted}"
        );
    }

    /// A climate beside the sky is the weather's: another kind of planet has other
    /// clouds, and one that is off is none.
    #[test]
    fn the_climate_beside_the_sky_makes_its_weather() {
        let ((mut world, sky), mut session) = (level(), scope(SessionKind::Editor));
        until(&mut world, &mut session, 0.0, |world| is_there(world, sky));
        let earth = covers(&world);
        let owner = attachments::owner_of(&world, sky).unwrap();
        let mut giant = ClimateComponent {
            kind: crate::ClimateKind::GasGiant,
            ..ClimateComponent::default()
        };
        giant.take_numbers();
        let climate = world.spawn();
        world.insert(climate, attachments::ComponentOwner::new(owner, true));
        world.insert(climate, giant);
        world.insert(owner, attachments::ComponentAttachments(vec![sky, climate]));
        let asked = |world: &World| {
            let of = world.get::<AtmosphereComponent>(sky).unwrap();
            Asked::by(of, climate::beside(world, sky)).unwrap()
        };
        let (giant, speed) = asked(&world);
        assert_eq!(giant.planet.climate.substances.len(), 3);
        // Earth's size here, so all goes as much faster.
        let smaller = giant.planet.planet.radius / 6.36e6;
        assert!((10.0..12.0).contains(&smaller), "{smaller}");
        assert!((speed / 1000.0 / smaller - 1.0).abs() < 0.01, "{speed}");

        go_on(&mut world, &mut session, 0.0);
        until(&mut world, &mut session, 0.0, |world| is_there(world, sky));
        assert!(off(&earth, &covers(&world)) > 0.05);
        attachments::set_enabled(&mut world, climate, false);
        assert_eq!(asked(&world).0.planet.climate.substances.len(), 1);
    }

    /// Each deck shows a substance of its own, and a sky with fewer decks than
    /// the air has substances leaves none out.
    #[test]
    fn each_deck_shows_its_own_substance() {
        let gas = Planet::gas_giant();
        let mut weather = Weather::new(ROUGH_SIDE, gas.planet, gas.climate, 3, move |_| gas.ground);
        // Each has clouds on another side of the planet.
        let hides: Vec<_> = weather
            .climate
            .substances
            .iter()
            .map(|kind| kind.hides)
            .collect();
        for (cell, air) in weather.air.iter_mut().enumerate() {
            let up = weather.grid.up(cell);
            air.vapour = Default::default();
            for (kind, hides) in hides.iter().enumerate() {
                air.cloud[kind] = if up[kind] > 0.3 { 10.0 * hides } else { 0.0 };
            }
        }
        let cloudy = |cell: usize, kinds: &std::ops::Range<usize>| {
            kinds.clone().any(|kind| weather.grid.up(cell)[kind] > 0.3)
        };
        for (decks, shows) in [
            (1, [0..3, 0..3, 0..3]),
            (2, [0..1, 1..3, 1..3]),
            (3, [0..1, 1..2, 2..3]),
            (4, [0..1, 1..2, 2..3]),
        ] {
            let regions = Moment::of(&weather, 1.0, decks).regions;
            for (deck, kinds) in shows.iter().enumerate() {
                let of = |full: bool| {
                    let cells = (0..regions.len()).filter(move |cell| cloudy(*cell, kinds) == full);
                    let (all, count) = cells.fold((0.0, 0.0), |(all, count), cell| {
                        (all + shown(regions[cell].anomalies[deck]), count + 1.0)
                    });
                    all / count
                };
                let (full, clear) = (of(true), of(false));
                assert!(full > clear + 1.0, "deck {deck} of {decks}: {full} {clear}");
            }
        }
    }

    #[test]
    fn a_planet_that_warms_during_play_keeps_its_weather() {
        let (mut world, sky) = level();
        let mut session = scope(SessionKind::Standalone);
        let owner = attachments::owner_of(&world, sky).unwrap();
        let mut custom = ClimateComponent::default();
        custom.kind = crate::ClimateKind::Custom;
        let climate = world.spawn();
        world.insert(climate, attachments::ComponentOwner::new(owner, true));
        world.insert(climate, custom);
        world.insert(owner, attachments::ComponentAttachments(vec![sky, climate]));
        until(&mut world, &mut session, 0.02, |world| {
            now(world, sky) > 0.0
        });
        let before = now(&world, sky);
        world
            .get_mut::<ClimateComponent>(climate)
            .unwrap()
            .warmest_c += 20.0;
        go_on(&mut world, &mut session, 0.02);
        assert!(now(&world, sky) >= before, "it began anew");
        assert!(is_there(&world, sky));
    }

    #[test]
    fn a_saved_game_goes_on_with_its_weather() {
        let ((mut world, sky), mut session) = (level(), scope(SessionKind::Headless));
        until(&mut world, &mut session, 0.05, |world| {
            now(world, sky) > 5000.0
        });
        before_save(&mut world, &mut session);
        let kept = world.get::<AtmosphereComponent>(sky).unwrap().clone();
        assert!(
            kept.weather_kept.len() < 450_000,
            "{}",
            kept.weather_kept.len()
        );

        let ((mut again, sky_again), mut other) = (level(), scope(SessionKind::Headless));
        again.insert(sky_again, kept);
        until(&mut again, &mut other, 0.0, |world| {
            is_there(world, sky_again)
        });
        assert_eq!(now(&again, sky_again), now(&world, sky));
        let off = off(&covers(&again), &covers(&world));
        assert!(off < 1e-3, "{off}");
    }

    #[test]
    fn a_player_has_the_servers_weather() {
        // The level's file has the object's id, and none for its component.
        let id = |world: &mut World, sky| {
            let meta = attachments::ComponentMeta {
                id: attachments::ComponentInstanceId::new(),
                class_name: crate::ATMOSPHERE_CLASS.into(),
                parent: None,
                class_slot: None,
            };
            world.insert(sky, meta);
            let owner = attachments::owner_of(world, sky).unwrap();
            world.insert(owner, attachments::ComponentAttachments(vec![sky]));
            world.insert(owner, pulsar_scene_model::StableId("Sky".into()));
        };
        let ((mut server, sky), mut session) = (level(), scope(SessionKind::Headless));
        id(&mut server, sky);
        // Not as the player's machine would have it by itself.
        server
            .get_mut::<AtmosphereComponent>(sky)
            .unwrap()
            .cloud_seed = 5;
        until(&mut server, &mut session, 0.05, |world| {
            now(world, sky) > 5000.0
        });

        let ((mut player, there), mut other) = (level(), scope(SessionKind::Standalone));
        id(&mut player, there);
        pulsar_class::replication::mirror_server(&mut player, 1);
        until(&mut player, &mut other, 0.0, |world| is_there(world, there));
        assert!(off(&covers(&player), &covers(&server)) > 0.05);
        let mut told = Vec::new();
        news(&server, true, &mut |key, piece| told.push((key, piece)));
        clouds::news(&server, true, &mut |key, piece| {
            assert_eq!(clouds::hear(&mut player, key, &piece), Ok(true));
        });
        assert!(
            told.iter()
                .all(|(_, piece)| piece.len() <= pulsar_class::replication::MAX_PIECE)
        );
        for (key, piece) in &told {
            assert_eq!(hear(&mut player, *key, piece), Ok(true));
        }
        go_on(&mut player, &mut other, 0.0);
        until(&mut player, &mut other, 0.0, |world| is_there(world, there));
        assert_eq!(now(&player, there), now(&server, sky));
        let off = off(&covers(&player), &covers(&server));
        assert!(off < 1e-3, "{off}");

        let mut more = 0;
        news(&server, false, &mut |_, _| more += 1);
        assert_eq!(more, 0, "nothing is new");
        for wrong in [&told[1].1[..12], &[7; 17], &[]] {
            assert!(hear(&mut player, 0, wrong).is_err());
        }
    }

    #[test]
    fn a_player_drifts_to_the_servers_warmth() {
        // A sky that both know, with a climate that only the server changed.
        let shared = |warmer_by: f32| {
            let (mut world, sky) = level();
            let meta = attachments::ComponentMeta {
                id: attachments::ComponentInstanceId::new(),
                class_name: crate::ATMOSPHERE_CLASS.into(),
                parent: None,
                class_slot: None,
            };
            world.insert(sky, meta);
            let owner = attachments::owner_of(&world, sky).unwrap();
            let mut custom = ClimateComponent {
                kind: crate::ClimateKind::Custom,
                ..ClimateComponent::default()
            };
            custom.warmest_c += warmer_by;
            let climate = world.spawn();
            world.insert(climate, attachments::ComponentOwner::new(owner, true));
            world.insert(climate, custom);
            world.insert(owner, attachments::ComponentAttachments(vec![sky, climate]));
            world.insert(owner, pulsar_scene_model::StableId("Sky".into()));
            (world, sky)
        };
        let ((mut server, sky), mut session) = (shared(20.0), scope(SessionKind::Headless));
        until(&mut server, &mut session, 0.05, |world| {
            now(world, sky) > 0.0
        });
        let ((mut player, there), mut other) = (shared(0.0), scope(SessionKind::Standalone));
        pulsar_class::replication::mirror_server(&mut player, 1);
        until(&mut player, &mut other, 0.0, |world| is_there(world, there));
        let mut told = Vec::new();
        news(&server, true, &mut |key, piece| told.push((key, piece)));
        for (key, piece) in &told {
            assert_eq!(hear(&mut player, *key, piece), Ok(true));
        }
        go_on(&mut player, &mut other, 0.0);
        let warmest = |world: &World, sky| {
            let weather = world.get::<WeatherInPlay>(sky).unwrap();
            weather.asked.planet.planet.warmest
        };
        assert_eq!(warmest(&player, there), warmest(&server, sky));
    }

    #[test]
    fn a_previewed_weather_runs_and_goes_back() {
        let ((mut world, sky), mut editor) = (level(), scope(SessionKind::Editor));
        until(&mut world, &mut editor, 0.05, |world| is_there(world, sky));
        go_on(&mut world, &mut editor, 0.05);
        assert_eq!(now(&world, sky), 0.0);
        assert!(!is_at_work(&world));

        editor.insert_resource(PreviewClock { speed: 60.0 });
        until(&mut world, &mut editor, 0.05, |world| {
            now(world, sky) > 3000.0
        });
        assert!(is_at_work(&world));

        editor.remove_resource::<PreviewClock>();
        until(&mut world, &mut editor, 0.05, |world| {
            is_there(world, sky) && !is_at_work(world)
        });
        assert_eq!(now(&world, sky), 0.0);
    }

    #[test]
    fn a_planet_has_noon_towards_its_star() {
        use pulsar_scene_model::{Name, Transform};

        let (mut world, sky) = level();
        let owner = attachments::owner_of(&world, sky).unwrap();
        let climate = world.spawn();
        let named = ClimateComponent {
            star: "Sun".into(),
            ..ClimateComponent::default()
        };
        world.insert(climate, attachments::ComponentOwner::new(owner, true));
        world.insert(climate, named);
        world.insert(owner, attachments::ComponentAttachments(vec![sky, climate]));
        let mut star = NamedObject::default();
        let mut toward =
            |world: &World, x: f64| sun_of(world, sky, Some(DVec3::X * x), &mut star, 1.0);
        // No object has the name, so the level's sun tells the hour.
        assert_eq!(toward(&world, 100.0), None);
        let object = world.spawn();
        world.insert(object, Name("Sun".into()));
        world.insert(object, Transform::default());
        // Planets on opposite sides of it.
        assert_eq!(toward(&world, 100.0), Some([-1.0, 0.0, 0.0]));
        assert_eq!(toward(&world, -100.0), Some([1.0, 0.0, 0.0]));
    }

    #[test]
    fn what_rains_is_told_by_its_substance() {
        let ((mut world, sky), mut session) = (level(), scope(SessionKind::Editor));
        let owner = attachments::owner_of(&world, sky).unwrap();
        // Earth with an ocean of two things that rain alike.
        let mut custom = ClimateComponent {
            kind: crate::ClimateKind::Custom,
            ..ClimateComponent::default()
        };
        let mut brine = custom.substances[0].clone();
        brine.name = "brine".into();
        custom.substances.push(brine);
        custom.substances[0].name = String::new();
        let climate = world.spawn();
        world.insert(climate, attachments::ComponentOwner::new(owner, true));
        world.insert(climate, custom);
        world.insert(owner, attachments::ComponentAttachments(vec![sky, climate]));
        until(&mut world, &mut session, 0.0, |world| is_there(world, sky));
        let mut named = std::collections::BTreeSet::new();
        for place in places() {
            let all = clouds::rain(&world, place);
            let each = clouds::rain_by_substance(&world, place);
            let sum: f64 = each.iter().map(|(_, rain)| rain).sum();
            assert!((sum - all).abs() <= 1e-6 * all, "{sum} of {all}");
            named.extend(each.into_iter().map(|(name, _)| name));
        }
        let named: Vec<&str> = named.iter().map(String::as_str).collect();
        assert_eq!(named, ["brine", "substance 1"]);
    }

    #[test]
    fn the_editor_shows_the_weather_that_a_game_begins_with() {
        let ((mut world, sky), mut session) = (level(), scope(SessionKind::Editor));
        until(&mut world, &mut session, 0.05, |world| is_there(world, sky));
        for _ in 0..50 {
            go_on(&mut world, &mut session, 0.05);
        }
        assert_eq!(now(&world, sky), 0.0);
        let first = covers(&world);
        world
            .get_mut::<AtmosphereComponent>(sky)
            .unwrap()
            .cloud_storminess = 0.0;
        go_on(&mut world, &mut session, 0.05);
        until(&mut world, &mut session, 0.0, |world| is_there(world, sky));
        assert!(off(&first, &covers(&world)) > 0.01, "another climate");
    }
}
