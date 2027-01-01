//! What the simulated weather of a planet is made from: how it turns under its
//! sun, its air, and what that carries and drops.
//!
//! A [`ClimateComponent`] beside a sky ([`crate::AtmosphereComponent`]) says it.
//! It begins from a kind of planet ([`ClimateKind`]) or is an author's own in
//! every number. A sky without one has Earth's.

use engine_class_derive::{engine_class, world_component};
use helio_component::components::reflected_list::ReflectedListItem;
use pulsar_reflection::{PropertyMetadata, ReflectError, ReflectResult, Reflectable, pulsar_type};
use pulsar_scene_model::attachments;
use pulsar_scenedb::{Entity, World as Level};
use serde::{Deserialize, Serialize};
use weather_sim::{
    Climate, Deck, Drops as Look, Ground, Lightning, Planet, SUBSTANCES, Source, Stream, Substance, Sun, World,
};

/// The class's name.
pub const CLIMATE_CLASS: &str = "ClimateComponent";

/// A kind of planet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Reflectable)]
pub enum ClimateKind {
    /// The numbers of the component.
    Custom,
    /// Seas, jets, storm tracks and rain.
    #[default]
    Earth,
    /// Thin, cold air, no water, and storms of dust, as on Mars.
    Desert,
    /// A cold moon where methane rains, as on Titan.
    Methane,
    /// Closed clouds of acid that go round the planet in days, as on Venus.
    Acid,
    /// No ground: belts, jets and three decks of clouds, as on Jupiter.
    GasGiant,
    /// An Earth that always shows its sun the same side.
    OneFace,
}

impl ClimateKind {
    pub const ALL: [Self; 7] = [
        Self::Custom,
        Self::Earth,
        Self::Desert,
        Self::Methane,
        Self::Acid,
        Self::GasGiant,
        Self::OneFace,
    ];

    fn world(self) -> Option<World> {
        Some(match self {
            Self::Custom => return None,
            Self::Earth => World::earth(),
            Self::Desert => World::desert(),
            Self::Methane => World::methane(),
            Self::Acid => World::acid(),
            Self::GasGiant => World::gas_giant(),
            Self::OneFace => World::one_face(),
        })
    }
}

/// How a substance gets into the air.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Reflectable)]
pub enum SubstanceSource {
    /// As vapour, from what is wet with it or from the deep.
    #[default]
    Rises,
    /// As dust that strong wind lifts from loose ground.
    Blown,
}

/// Something that the air carries and that makes clouds: water, methane, dust.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[derive(PartialEq)]
#[serde(default)]
pub struct ClimateSubstance {
    /// What a game asks for it by: `water`, `acid`. One without a name is
    /// `substance` and its place in the list.
    #[property]
    #[serde(default)]
    pub name: String,
    #[property]
    pub source: SubstanceSource,
    /// Days in which it fills dry air, in a wind of 10 m/s. For what rises.
    #[property(min = 0.05, max = 100000.0, step = 0.5)]
    pub rises_in_days: f32,
    /// The wind that lifts it (m/s). For what is blown.
    #[property(min = 0.1, max = 1000.0, step = 1.0)]
    pub lifts_over_m_s: f32,
    /// How much twice that wind lifts, in grams an hour from a square metre.
    /// For what is blown.
    #[property(min = 0.0, max = 10000.0, step = 0.1)]
    pub lifts_g_per_hour: f32,
    /// The most vapour that the air holds where it is warmest, kg over a square
    /// metre: for water, mm of rain. 0 for what is no vapour, like dust.
    #[property(min = 0.0, max = 100000.0, step = 1.0)]
    pub holds_kg: f32,
    /// How much less of it, in percent, for each degree that the air is colder.
    #[property(min = 0.0, max = 100.0, step = 0.5)]
    pub less_each_degree_percent: f32,
    /// Heat that a kg frees as it becomes cloud (kJ). It drives towers.
    #[property(min = 0.0, max = 100000.0, step = 100.0)]
    pub heat_kj: f32,
    /// How full of vapour the air is when clouds begin: 0 dry, 1 full.
    #[property(min = 0.0, max = 1.0, step = 0.01)]
    pub clouds_from: f32,
    /// Hours in which a cloud rains out.
    #[property(min = 0.1, max = 100000.0, step = 1.0)]
    pub falls_in_hours: f32,
    /// Kg over a square metre that stay up as cloud and never fall.
    #[property(min = 0.0, max = 10000.0, step = 0.01)]
    pub stays_kg: f32,
    /// Kg over a square metre that hide two thirds of the sky.
    #[property(min = 0.000001, max = 10000.0, step = 0.01)]
    pub hides_kg: f32,
    /// On a planet whose deep gas streams in belts: 1 it rises in the belts and
    /// sinks between them, -1 the other way round, 0 it rises everywhere.
    #[property(min = -1.0, max = 1.0, step = 0.1)]
    pub in_belts: f32,
    /// Under this it falls as snow.
    #[property(min = -273.0, max = 5000.0, step = 1.0)]
    pub freezes_c: f32,
    /// Where its clouds begin over the ground, and how much higher in dry air.
    #[property(min = 0.0, max = 1000.0, step = 0.1)]
    pub base_km: f32,
    #[property(min = 0.0, max = 1000.0, step = 0.1)]
    pub base_when_dry_km: f32,
    /// How thick a flat sheet of it is, how much thicker heaps are, and towers.
    #[property(min = 0.0, max = 1000.0, step = 0.1)]
    pub sheet_km: f32,
    #[property(min = 0.0, max = 1000.0, step = 0.1)]
    pub heap_km: f32,
    #[property(min = 0.0, max = 1000.0, step = 0.1)]
    pub tower_km: f32,
    /// The colour of the drops of its rain (linear), how many times as large
    /// as water's they are, and how many times as fast they fall in the same
    /// gravity.
    #[property]
    pub drop_colour: [f32; 3],
    #[property(min = 0.1, max = 10.0, step = 0.1)]
    pub drop_size: f32,
    #[property(min = 0.05, max = 10.0, step = 0.05)]
    pub fall_speed: f32,
    /// The colour of its storms' lightning (linear), and how many times as many
    /// flashes they have as water's. 0 has none.
    #[property]
    pub lightning_colour: [f32; 3],
    #[property(min = 0.0, max = 10.0, step = 0.05)]
    pub lightning_amount: f32,
}

/// 0 degrees Celsius.
const FREEZING_K: f64 = 273.15;

/// To the thousandth: an `f32` has no more.
fn kelvin(celsius: f32) -> f64 {
    ((f64::from(celsius) + FREEZING_K) * 1000.0).round() / 1000.0
}

impl ClimateSubstance {
    fn of(substance: &Substance) -> Self {
        let deck = &substance.deck;
        let km = |m: f64| (m / 1000.0) as f32;
        let (source, rises, over, lifts) = match substance.source {
            Source::Rises(days) => (SubstanceSource::Rises, days, 12.0, 0.0),
            Source::Blown { over, lifts } => (SubstanceSource::Blown, 2.0, over, lifts),
        };
        Self {
            name: substance.name.clone(),
            source,
            rises_in_days: rises as f32,
            lifts_over_m_s: over as f32,
            lifts_g_per_hour: (lifts * 1000.0) as f32,
            holds_kg: substance.holds as f32,
            less_each_degree_percent: (substance.each_degree * 100.0) as f32,
            heat_kj: (substance.heat / 1000.0) as f32,
            clouds_from: substance.clouds_from as f32,
            falls_in_hours: substance.falling_hours as f32,
            stays_kg: substance.stays_below as f32,
            hides_kg: substance.hides as f32,
            in_belts: substance.in_belts as f32,
            freezes_c: (substance.freezes - FREEZING_K) as f32,
            base_km: km(deck.base),
            base_when_dry_km: km(deck.dry),
            sheet_km: km(deck.sheet),
            heap_km: km(deck.heap),
            tower_km: km(deck.tower),
            drop_colour: substance.drops.colour.map(|v| v as f32),
            drop_size: substance.drops.size as f32,
            fall_speed: substance.drops.speed as f32,
            lightning_colour: substance.lightning.colour.map(|v| v as f32),
            lightning_amount: substance.lightning.amount as f32,
        }
    }

    fn substance(&self) -> Substance {
        let m = |km: f32| f64::from(km) * 1000.0;
        Substance {
            name: self.name.clone(),
            source: match self.source {
                SubstanceSource::Rises => Source::Rises(self.rises_in_days.into()),
                SubstanceSource::Blown => Source::Blown {
                    over: self.lifts_over_m_s.into(),
                    lifts: f64::from(self.lifts_g_per_hour) / 1000.0,
                },
            },
            holds: self.holds_kg.into(),
            each_degree: f64::from(self.less_each_degree_percent) / 100.0,
            heat: f64::from(self.heat_kj) * 1000.0,
            clouds_from: self.clouds_from.into(),
            falling_hours: self.falls_in_hours.into(),
            stays_below: self.stays_kg.into(),
            freezes: kelvin(self.freezes_c),
            hides: self.hides_kg.into(),
            in_belts: self.in_belts.into(),
            deck: Deck {
                base: m(self.base_km),
                dry: m(self.base_when_dry_km),
                sheet: m(self.sheet_km),
                heap: m(self.heap_km),
                tower: m(self.tower_km),
            },
            drops: Look {
                colour: self.drop_colour.map(f64::from),
                size: self.drop_size.into(),
                speed: self.fall_speed.into(),
            },
            lightning: Lightning {
                colour: self.lightning_colour.map(f64::from),
                amount: self.lightning_amount.into(),
            },
        }
    }
}

impl Default for ClimateSubstance {
    fn default() -> Self {
        Self::of(&Substance::water())
    }
}

impl ReflectedListItem for ClimateSubstance {
    const CLASS_NAME: &'static str = "ClimateSubstance";
    const NOUN: &'static str = "substance";
    const MAX_ITEMS: usize = SUBSTANCES;

    fn title(&self, index: usize) -> String {
        let what = match self.source {
            SubstanceSource::Rises => "Vapour",
            SubstanceSource::Blown => "Dust",
        };
        format!("{}. {what}, clouds from {} km", index + 1, self.base_km)
    }

    fn shows(&self, prop: &PropertyMetadata) -> bool {
        match prop.name {
            "lifts_over_m_s" | "lifts_g_per_hour" => self.source == SubstanceSource::Blown,
            "rises_in_days"
            | "holds_kg"
            | "less_each_degree_percent"
            | "heat_kj"
            | "clouds_from"
            | "base_when_dry_km" => self.source == SubstanceSource::Rises,
            _ => true,
        }
    }
}

fn write_substance(value: &ClimateSubstance) -> ReflectResult<serde_json::Value> {
    serde_json::to_value(value).map_err(|e| ReflectError::SerializationFailed(e.to_string()))
}

fn read_substance(value: serde_json::Value) -> ReflectResult<ClimateSubstance> {
    serde_json::from_value(value).map_err(|e| ReflectError::DeserializationFailed(e.to_string()))
}

/// Read and written as JSON, in the inspector's list and in history.
#[pulsar_type(serialize_json_with = write_substance, deserialize_json_with = read_substance)]
pub type RegisteredClimateSubstance = ClimateSubstance;

/// The properties that make a climate Custom when one of them changes.
pub const CLIMATE_NUMBERS: &[&str] = &[
    "radius_km",
    "day_hours",
    "gravity_m_s2",
    "one_face",
    "sun_side",
    "sun_latitude_deg",
    "day_and_night_c",
    "air_km",
    "air_density_kg_m3",
    "air_heat_j_kg",
    "warmest_c",
    "upper_air_warmer_by_c",
    "cool_air_at_warmest_km",
    "cool_air_at_coldest_km",
    "colder_each_km_c",
    "warming_days",
    "ground_slows_in_days",
    "upper_slows_in_days",
    "air_loses_w_m2",
    "jet_m_s",
    "jet_reach_deg",
    "belts_m_s",
    "belt_pairs",
    "storminess",
    "storm_size_km",
    "storm_m_s_per_day",
    "storm_days",
    "ground_of_level",
    "wet_ground",
    "loose_ground",
    "substances",
];

/// The climate of the sky on the same object.
///
/// Saved data is version 2: version 1 had no `star`.
#[engine_class(
    version = 2,
    category = "Rendering",
    clone,
    debug,
    serialize,
    deserialize
)]
#[category("Climate", category_color = "#A9B8C8")]
#[category("Planet", category_color = "#8F8F8F")]
#[category("Sun", category_color = "#E6C68D")]
#[category("Air", category_color = "#6F9FD1")]
#[category("Streams Below", category_color = "#C98F6F")]
#[category("Storms", category_color = "#8FA8E0")]
#[category("Ground", category_color = "#9F8F6F")]
#[category("Substances", category_color = "#C9D3DE")]
#[serde(default)]
pub struct ClimateComponent {
    #[property(category = "Climate")]
    pub enabled: bool,
    /// A kind of planet. Choosing one writes its numbers below, and changing one
    /// of those makes it Custom.
    #[property(category = "Climate")]
    pub kind: ClimateKind,
    /// Radius of the planet that this weather is for. A smaller one in the game
    /// has it made smaller, and so faster.
    #[property(min = 1000.0, max = 1000000.0, step = 100.0, category = "Planet")]
    pub radius_km: f32,
    /// How long it takes to turn once. The faster, the more belts and the
    /// tighter the storms. Below 0 it turns the other way, and 0 is not at all.
    #[property(min = -1000000.0, max = 1000000.0, step = 1.0, category = "Planet")]
    pub day_hours: f32,
    #[property(min = 0.01, max = 1000.0, step = 0.1, category = "Planet")]
    pub gravity_m_s2: f32,
    /// It always shows its sun the same side. Otherwise it turns under it, and
    /// is warm by latitude.
    #[property(category = "Sun")]
    pub one_face: bool,
    /// Which side that is, from the planet's centre.
    #[property(category = "Sun")]
    pub sun_side: [f32; 3],
    /// The object, by name or id, that is the sun of this planet: its weather
    /// has noon on the side that faces it. Empty is the level's sun.
    #[property(category = "Sun")]
    #[added(in = 2)]
    pub star: String,
    /// The latitude where the sun is overhead: 0 at the equinox, 23 in Earth's
    /// northern summer, -23 in its winter.
    #[property(min = -90.0, max = 90.0, step = 1.0, category = "Sun")]
    pub sun_latitude_deg: f32,
    /// How far dry ground gets from the coldest to the warmest hour of a clear
    /// day where the sun is overhead at noon. Damp ground, clouds and a low sun
    /// make it less, and a sea has none. The level's sun tells the hour. By day
    /// it raises storms over land, and by night the cold brings mist.
    #[property(min = 0.0, max = 1000.0, step = 1.0, category = "Sun")]
    pub day_and_night_c: f32,
    /// How thick the air is that has the weather.
    #[property(min = 1.0, max = 30000.0, step = 1.0, category = "Air")]
    pub air_km: f32,
    /// What a cubic metre near the ground weighs (kg), and the heat that warms a
    /// kg of it by a degree (J).
    #[property(min = 0.0001, max = 1000.0, step = 0.1, category = "Air")]
    pub air_density_kg_m3: f32,
    #[property(min = 100.0, max = 20000.0, step = 10.0, category = "Air")]
    pub air_heat_j_kg: f32,
    /// Near the ground where the sun warms it most.
    #[property(min = -272.0, max = 5000.0, step = 1.0, category = "Air")]
    pub warmest_c: f32,
    /// How much warmer the upper air is than the lower, both brought to one
    /// height. The more, the faster the jets.
    #[property(min = 0.01, max = 2500.0, step = 1.0, category = "Air")]
    pub upper_air_warmer_by_c: f32,
    /// How thick the lower, cooler air is where the sun warms it most and where
    /// least. The difference is what drives the winds.
    #[property(min = 0.1, max = 30000.0, step = 0.5, category = "Air")]
    pub cool_air_at_warmest_km: f32,
    #[property(min = 0.1, max = 30000.0, step = 0.5, category = "Air")]
    pub cool_air_at_coldest_km: f32,
    /// How much colder it is for each km that it is thicker.
    #[property(min = 0.0, max = 100.0, step = 0.5, category = "Air")]
    pub colder_each_km_c: f32,
    /// Days in which the sun and the night sky bring the air back to that, in
    /// which the ground slows the lower wind, and in which the upper one loses
    /// its speed.
    #[property(min = 0.05, max = 100000.0, step = 1.0, category = "Air")]
    pub warming_days: f32,
    #[property(min = 0.05, max = 100000.0, step = 1.0, category = "Air")]
    pub ground_slows_in_days: f32,
    #[property(min = 0.05, max = 100000.0, step = 1.0, category = "Air")]
    pub upper_slows_in_days: f32,
    /// Heat that the air loses to space where the sun warms it most, W/m², and
    /// that only its clouds give back as they form. The more, the more it rains
    /// and the stronger the trade winds.
    #[property(min = 0.0, max = 100000.0, step = 10.0, category = "Air")]
    pub air_loses_w_m2: f32,
    /// The deep gas of a planet without ground streams: to the east at the
    /// equator, m/s, and so many degrees from there.
    #[property(min = -5000.0, max = 5000.0, step = 1.0, category = "Streams Below")]
    pub jet_m_s: f32,
    #[property(min = 0.0, max = 180.0, step = 1.0, category = "Streams Below")]
    pub jet_reach_deg: f32,
    /// Its belts elsewhere, one to the east and the next to the west, m/s, and
    /// how many pairs of them there are from the equator to a pole.
    #[property(min = -5000.0, max = 5000.0, step = 1.0, category = "Streams Below")]
    pub belts_m_s: f32,
    #[property(min = 0.0, max = 12.0, step = 0.5, category = "Streams Below")]
    pub belt_pairs: f32,
    /// How many of the lows and highs are strong: 0 none, 1 many.
    #[property(min = 0.0, max = 1.0, step = 0.05, category = "Storms")]
    pub storminess: f32,
    /// From one storm to the next.
    #[property(min = 100.0, max = 1000000.0, step = 100.0, category = "Storms")]
    pub storm_size_km: f32,
    /// How much faster the strongest get, m/s a day, and for how many days.
    #[property(min = 0.0, max = 10000.0, step = 1.0, category = "Storms")]
    pub storm_m_s_per_day: f32,
    #[property(min = 0.1, max = 1000.0, step = 0.5, category = "Storms")]
    pub storm_days: f32,
    /// The seas, the soil and the sand of the level's planet say how wet and how
    /// loose its ground is, and the numbers below only what they do not. Without
    /// it those are the ground all over. Mountains are the level's in any case.
    #[property(category = "Ground")]
    pub ground_of_level: bool,
    /// How much of the ground always gives what rises: 1 a sea all over, 0 dry
    /// rock.
    #[property(min = 0.0, max = 1.0, step = 0.05, category = "Ground")]
    pub wet_ground: f32,
    /// How much loose dust or sand there is to blow: 1 a desert all over, 0
    /// none.
    #[property(min = 0.0, max = 1.0, step = 0.05, category = "Ground")]
    pub loose_ground: f32,
    /// What the air carries. The first three count.
    #[property(category = "Substances")]
    pub substances: Vec<ClimateSubstance>,
}

impl Default for ClimateComponent {
    fn default() -> Self {
        Self {
            kind: ClimateKind::Earth,
            ..Self::of(&World::earth())
        }
    }
}

const DAY: f64 = 86_400.0;
/// From the coldest hour to the warmest, as a part of [`Climate::swings`].
const DAY_AND_NIGHT: f64 = 1.1;

impl ClimateComponent {
    /// The numbers of `world`, as Custom.
    fn of(world: &World) -> Self {
        let (planet, climate) = (&world.planet, &world.climate);
        let km = |m: f64| (m / 1000.0) as f32;
        let (sun_latitude, sun_side) = match climate.sun {
            Sun::Turns(overhead) => (overhead.asin().to_degrees(), [0.0, 0.0, 1.0]),
            Sun::Stays(sun) => (0.0, sun.map(|v| v as f32)),
        };
        let turns = std::f64::consts::TAU / 3600.0 / planet.turning;
        Self {
            enabled: true,
            kind: ClimateKind::Custom,
            radius_km: km(planet.radius),
            day_hours: if turns.is_finite() { turns as f32 } else { 0.0 },
            gravity_m_s2: planet.gravity as f32,
            one_face: matches!(climate.sun, Sun::Stays(_)),
            sun_side,
            star: String::new(),
            sun_latitude_deg: sun_latitude as f32,
            day_and_night_c: (climate.swings * DAY_AND_NIGHT) as f32,
            air_km: km(planet.air),
            air_density_kg_m3: planet.weight as f32,
            air_heat_j_kg: planet.heat as f32,
            warmest_c: (planet.warmest - FREEZING_K) as f32,
            upper_air_warmer_by_c: planet.warmer as f32,
            cool_air_at_warmest_km: km(climate.low_at_warmest),
            cool_air_at_coldest_km: km(climate.low_at_coldest),
            colder_each_km_c: (climate.colder * 1000.0) as f32,
            warming_days: climate.warming_days as f32,
            air_loses_w_m2: climate.loses as f32,
            ground_slows_in_days: climate.ground_days as f32,
            upper_slows_in_days: climate.aloft_days as f32,
            jet_m_s: climate.below.equator as f32,
            jet_reach_deg: climate.below.reach.to_degrees() as f32,
            belts_m_s: climate.below.belts as f32,
            belt_pairs: climate.below.pairs as f32,
            storminess: climate.storminess as f32,
            storm_size_km: km(climate.storm_size),
            storm_m_s_per_day: (climate.storm_push * DAY) as f32,
            storm_days: climate.storm_days as f32,
            ground_of_level: world.from_soil,
            wet_ground: world.ground.wet as f32,
            loose_ground: world.ground.loose as f32,
            substances: climate
                .substances
                .iter()
                .map(ClimateSubstance::of)
                .collect(),
        }
    }

    /// Writes the numbers of its kind into it. Custom keeps its own.
    pub fn take_numbers(&mut self) {
        if let Some(world) = self.kind.world() {
            *self = Self {
                enabled: self.enabled,
                kind: self.kind,
                star: std::mem::take(&mut self.star),
                ..Self::of(&world)
            };
        }
    }

    /// The planet and the climate that this is, made so that the weather can be
    /// computed.
    pub fn world(&self) -> World {
        if let Some(world) = self.kind.world() {
            return world;
        }
        let m = |km: f32| f64::from(km) * 1000.0;
        let turning = std::f64::consts::TAU / 3600.0 / f64::from(self.day_hours);
        World {
            planet: Planet {
                radius: m(self.radius_km),
                turning: if turning.is_finite() { turning } else { 0.0 },
                axis: [0.0, 1.0, 0.0],
                air: m(self.air_km),
                gravity: self.gravity_m_s2.into(),
                weight: self.air_density_kg_m3.into(),
                heat: self.air_heat_j_kg.into(),
                warmest: kelvin(self.warmest_c),
                warmer: self.upper_air_warmer_by_c.into(),
            },
            climate: Climate {
                sun: if self.one_face {
                    Sun::Stays(self.sun_side.map(f64::from))
                } else {
                    Sun::Turns(f64::from(self.sun_latitude_deg).to_radians().sin())
                },
                low_at_warmest: m(self.cool_air_at_warmest_km),
                low_at_coldest: m(self.cool_air_at_coldest_km),
                warming_days: self.warming_days.into(),
                loses: self.air_loses_w_m2.into(),
                ground_days: self.ground_slows_in_days.into(),
                aloft_days: self.upper_slows_in_days.into(),
                below: Stream {
                    equator: self.jet_m_s.into(),
                    reach: f64::from(self.jet_reach_deg).to_radians(),
                    belts: self.belts_m_s.into(),
                    pairs: self.belt_pairs.into(),
                },
                swings: f64::from(self.day_and_night_c) / DAY_AND_NIGHT,
                colder: f64::from(self.colder_each_km_c) / 1000.0,
                substances: self
                    .substances
                    .iter()
                    .take(SUBSTANCES)
                    .map(ClimateSubstance::substance)
                    .collect(),
                storminess: self.storminess.into(),
                storm_size: m(self.storm_size_km),
                storm_push: f64::from(self.storm_m_s_per_day) / DAY,
                storm_days: self.storm_days.into(),
            },
            ground: Ground {
                height: 0.0,
                wet: self.wet_ground.into(),
                loose: self.loose_ground.into(),
                // Only a level's own soil gets wet and dry.
                soaks: 0.0,
                moist: 0.0,
            },
            from_soil: self.ground_of_level,
        }
        .sound()
    }
}

#[world_component]
impl ClimateComponent {}

#[pulsar_scenedb::component_methods]
impl ClimateComponent {
    /// Makes this the climate of a kind of planet (`Earth`, `Desert`, `Methane`,
    /// `Acid`, `GasGiant`, `OneFace`), with its numbers to change from there.
    #[world_method(category = "Climate")]
    fn begin_from(level: &mut Level, entity: Entity, kind: String) -> Result<(), String> {
        let known = ClimateKind::ALL
            .into_iter()
            .find(|known| format!("{known:?}").eq_ignore_ascii_case(&kind))
            .filter(|kind| *kind != ClimateKind::Custom)
            .ok_or_else(|| format!("no kind of planet is called {kind:?}"))?;
        let mut climate = level
            .get_mut::<ClimateComponent>(entity)
            .ok_or("the object has no climate")?;
        climate.kind = known;
        climate.take_numbers();
        Ok(())
    }

    /// Makes the climate one of its own numbers: after one of them changed it is
    /// no kind of planet that has a name.
    #[world_method(category = "Climate")]
    fn make_custom(level: &mut Level, entity: Entity) -> Result<(), String> {
        let mut climate = level
            .get_mut::<ClimateComponent>(entity)
            .ok_or("the object has no climate")?;
        climate.kind = ClimateKind::Custom;
        Ok(())
    }
}

/// The climate beside the component `sky`, if its object has one that is on.
pub fn beside(level: &Level, sky: Entity) -> Option<&ClimateComponent> {
    let object = attachments::owner_of(level, sky)?;
    attachments::enabled_components_of::<ClimateComponent>(level, object)
        .into_iter()
        .map(|(_, climate)| climate)
        .find(|climate| climate.enabled)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What an author bakes and does not change is the weather of that kind.
    #[test]
    fn the_numbers_of_a_kind_are_that_kind() {
        for kind in ClimateKind::ALL {
            let Some(world) = kind.world() else { continue };
            let baked = ClimateComponent::of(&world).world();
            let numbers = |world: &World| -> Vec<f64> {
                format!("{world:?}")
                    .split(|c: char| !(c.is_ascii_digit() || "-.e".contains(c)))
                    .filter_map(|number| number.parse().ok())
                    .collect()
            };
            let (ours, theirs) = (numbers(&baked), numbers(&world));
            assert_eq!(ours.len(), theirs.len(), "{kind:?}");
            for (a, b) in ours.iter().zip(&theirs) {
                assert!(
                    (a - b).abs() <= 1e-5 * b.abs().max(1e-6),
                    "{a} {b} {kind:?}"
                );
            }
        }
    }

    #[test]
    fn a_kind_brings_its_numbers_and_they_make_it_custom() {
        let mut level = Level::default();
        let sky = level.spawn();
        level.insert(sky, ClimateComponent::default());
        ClimateComponent::begin_from(&mut level, sky, "desert".into()).unwrap();
        let desert = level.get::<ClimateComponent>(sky).unwrap().clone();
        assert_eq!(desert.kind, ClimateKind::Desert);
        assert_eq!(desert.substances[0].source, SubstanceSource::Blown);
        ClimateComponent::make_custom(&mut level, sky).unwrap();
        let custom = level.get::<ClimateComponent>(sky).unwrap();
        assert_eq!(custom.kind, ClimateKind::Custom);
        assert_eq!(custom.gravity_m_s2, desert.gravity_m_s2);
        for wrong in ["Custom", "Moon"] {
            assert!(ClimateComponent::begin_from(&mut level, sky, wrong.into()).is_err());
        }
    }

    #[test]
    fn a_climate_saved_before_stars_loads() {
        use pulsar_world_registry::schema::Versioned;
        let desert = ClimateKind::Desert;
        let mut saved = ClimateComponent {
            kind: desert,
            ..ClimateComponent::default()
        };
        saved.take_numbers();
        let mut data = serde_json::to_value(&saved).unwrap();
        data.as_object_mut().unwrap().remove("star");
        assert_eq!(ClimateComponent::SCHEMA.upgrade(&mut data), Ok(Some(1)));
        let loaded: ClimateComponent = serde_json::from_value(data).unwrap();
        assert_eq!(loaded.kind, desert);
        assert_eq!(loaded.warmest_c, saved.warmest_c);
        assert_eq!(loaded.substances, saved.substances);
        assert_eq!(loaded.star, "");
    }

    #[test]
    fn every_number_is_listed() {
        use pulsar_reflection::EngineClass;
        let all = ClimateComponent::default().get_properties();
        let mut numbers: Vec<_> = all.iter().map(|property| property.name).collect();
        // The star is not one of the numbers of a kind of planet.
        numbers.retain(|name| !["enabled", "kind", "star"].contains(name));
        assert_eq!(numbers, CLIMATE_NUMBERS);
    }

    #[test]
    fn whatever_is_written_is_a_planet() {
        let wild = ClimateComponent {
            kind: ClimateKind::Custom,
            day_hours: 0.0,
            air_km: f32::NAN,
            warmest_c: -5000.0,
            cool_air_at_coldest_km: 1.0e9,
            substances: vec![ClimateSubstance::default(); 9],
            ..ClimateComponent::default()
        };
        let world = wild.world();
        assert_eq!(world.clone().sound(), world);
        assert_eq!(world.climate.substances.len(), SUBSTANCES);
    }
}
