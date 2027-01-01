//! What makes the weather: the sun heats the tropics, the ground slows the
//! wind, water rises from the sea and the soil, becomes cloud and falls as rain.

use crate::grid::Grid;
use crate::math::{V3, add, cross, dot, scale, sub};
use crate::soil::Soil;
use crate::weather::{Air, Planet};

const DAY: f64 = 86_400.0;
/// Of the most that the air holds, what is no cloud any more.
const LEAST_CLOUD: f64 = 2.0e-8;
/// Of all the air, a layer that the wind mixes with the other.
pub(crate) const THIN: f64 = 0.1;

/// The most substances that the air carries.
pub const SUBSTANCES: usize = 3;

/// Where the sun warms a planet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sun {
    /// The planet turns under it, so it warms by latitude: most where it is
    /// overhead, which is the sine of that latitude. 0 is the equator, and it
    /// swings with the seasons.
    Turns(f64),
    /// The planet always shows it this face: a direction from its centre.
    Stays(V3),
}

/// The wind of what lies below the air: still ground, or the deep gas of a
/// planet without one, which streams in belts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stream {
    /// m/s to the east at the equator, and how far it reaches from there
    /// (radians).
    pub equator: f64,
    pub reach: f64,
    /// m/s of the belts elsewhere, one to the east and the next to the west,
    /// and how many pairs there are from the equator to a pole.
    pub belts: f64,
    pub pairs: f64,
}

impl Stream {
    /// m/s to the east where the sine of the latitude is `sine`.
    fn at(&self, sine: f64) -> f64 {
        if self.equator == 0.0 && self.belts == 0.0 {
            return 0.0;
        }
        let latitude = sine.clamp(-1.0, 1.0).asin();
        let near = (-(latitude / self.reach.max(1.0e-3)).powi(2)).exp();
        let belts = (4.0 * self.pairs * latitude.abs()).cos() * latitude.cos();
        self.equator * near + self.belts * belts * (1.0 - near)
    }

    /// How much higher than elsewhere the lower air's top is at a sine of the
    /// latitude, m, where that height and the planet's turning hold the stream
    /// up: the lower air is thick and cold on the side of a stream that the
    /// turning pushes it to. Its mean over the planet is 0.
    fn held(&self, planet: &Planet) -> [f64; HELD] {
        let mut held = [0.0; HELD];
        let step = 2.0 / (HELD - 1) as f64;
        // By the sine, so each of them is as much of the planet as any other.
        let rises = |k: usize| {
            let sine = (-1.0 + (k as f64 - 0.5) * step).clamp(-1.0, 1.0);
            let along = planet.radius / (1.0 - sine * sine).sqrt();
            -2.0 * planet.turning * sine * self.at(sine) * along * step / planet.gravity_between()
        };
        for k in 1..HELD {
            held[k] = held[k - 1] + rises(k);
        }
        let mean = held.iter().sum::<f64>() / HELD as f64;
        held.map(|v| v - mean)
    }

    /// The wind at `up`, along the circles of latitude.
    pub(crate) fn over(&self, planet: &Planet, up: V3) -> V3 {
        let sine = dot(planet.axis, up);
        let across = (1.0 - sine * sine).max(1.0e-4).sqrt();
        scale(cross(planet.axis, up), self.at(sine) / across)
    }
}

/// Places from pole to pole where [`Stream::held`] is known.
const HELD: usize = 257;

/// How much higher the lower air's top is over each cell because of what streams
/// below it.
#[derive(Default)]
pub(crate) struct Held {
    of: Stream,
    /// The gravity between the two layers that holds them there.
    under: f64,
    /// m. Empty where nothing streams.
    pub cells: Vec<f64>,
    /// The most of them, up or down.
    most: f64,
    /// Of the pressure that goes with it, how far apart its values are at each
    /// side when they come from the two cells.
    pub sides: Vec<f32>,
}

impl Held {
    /// Up to date with what streams `below`.
    pub(crate) fn follow(&mut self, below: Stream, grid: &Grid, planet: &Planet) {
        if self.of == below && self.under == planet.gravity_between() {
            return;
        }
        (self.of, self.under) = (below, planet.gravity_between());
        let held = below.held(planet);
        let height = |up: &V3| {
            let at = (dot(planet.axis, *up).clamp(-1.0, 1.0) + 1.0) * 0.5 * (HELD - 1) as f64;
            let first = (at as usize).min(HELD - 2);
            held[first] + (held[first + 1] - held[first]) * (at - first as f64)
        };
        self.cells = grid.up.iter().map(height).collect();
        self.most = held.iter().fold(0.0, |most, v| v.abs().max(most));
        self.sides = grid.apart(&self.cells, planet.gravity_between());
    }

    fn at(&self, cell: usize) -> f64 {
        self.cells.get(cell).copied().unwrap_or(0.0)
    }

    /// 1 in the middle of a belt, which turns as lows do and is warm, -1 in the
    /// middle of a zone between two of them.
    pub(crate) fn belt(&self, cell: usize) -> f64 {
        -self.at(cell) / self.most.max(1.0)
    }
}

/// How a substance gets into the air.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Source {
    /// As vapour from what is [wet](Ground::wet) with it, or from the deep: the
    /// days in which that fills dry air, in a wind of 10 m/s.
    Rises(f64),
    /// As dust that wind over this many m/s lifts from [loose](Ground::loose)
    /// ground, and kg/m² an hour in twice that wind.
    Blown { over: f64, lifts: f64 },
}

/// What the air carries that makes clouds: water, methane, ammonia, dust.
#[derive(Clone, Debug, PartialEq)]
pub struct Substance {
    /// What a game calls it: `water`, `methane`, `dust`. Empty for one that
    /// nobody named. The weather does not read it.
    pub name: String,
    pub source: Source,
    /// The most vapour that the lower air holds where it is warmest, kg/m² (mm
    /// of water). 0 for what is no vapour, like dust.
    pub holds: f64,
    /// How much less of it, as a share, for each degree that it is colder.
    pub each_degree: f64,
    /// J that a kg frees as it becomes cloud.
    pub heat: f64,
    /// How full of vapour the air is when clouds begin, of what it can hold.
    pub clouds_from: f64,
    /// Hours in which a cloud falls out, and what it holds without that
    /// (kg/m²).
    pub falling_hours: f64,
    pub stays_below: f64,
    /// Under this many K it falls as snow.
    pub freezes: f64,
    /// kg/m² of cloud that hide two thirds of the sky.
    pub hides: f64,
    /// Over [belts](Climate::below), how much more of it the deep gas brings up
    /// than between them: 1 it rises in belts and sinks between them, -1 the
    /// other way round, 0 it rises everywhere.
    pub in_belts: f64,
    pub deck: Deck,
    /// How its rain looks. The weather does not read it.
    pub drops: Drops,
    pub lightning: Lightning,
}

/// The lightning of a substance's storms beside that of water's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lightning {
    /// Linear. Water's is that of air at 25,000 K.
    pub colour: [f64; 3],
    /// How many times as many flashes. 0 has none.
    pub amount: f64,
}

impl Lightning {
    pub const WATER: Self = Self {
        colour: [0.75, 0.84, 1.0],
        amount: 1.0,
    };
}

/// How the drops of a substance look beside those of water.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drops {
    /// Linear.
    pub colour: [f64; 3],
    /// How many times as large, and as fast in the same gravity.
    pub size: f64,
    pub speed: f64,
}

impl Drops {
    pub const WATER: Self = Self {
        colour: [1.0; 3],
        size: 1.0,
        speed: 1.0,
    };
}

/// How high the clouds of a substance are, m.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Deck {
    /// Where they begin over the ground, and how much higher in dry air.
    pub base: f64,
    pub dry: f64,
    /// How thick a flat sheet is, how much thicker heaps are, and towers.
    pub sheet: f64,
    pub heap: f64,
    pub tower: f64,
}

/// Most vapour is near the sea: this far up, in m, there is a third of it left.
const VAPOUR_HEIGHT: f64 = 2200.0;

impl Planet {
    /// K that air gets warmer up in a tower for each that it is warmer at the
    /// ground and as damp, where it can hold `holds` kg/m²: it brings more vapour,
    /// which gives its heat up there.
    pub(crate) fn rises_by(&self, substance: &Substance, holds: f64) -> f64 {
        let vapour = holds / (self.weight * VAPOUR_HEIGHT);
        1.0 + substance.heat * vapour * substance.each_degree / self.heat
    }
}

impl Substance {
    /// Water as on Earth.
    pub fn water() -> Self {
        Self {
            name: "water".into(),
            source: Source::Rises(1.4),
            holds: 50.0,
            each_degree: 0.065,
            heat: 2.5e6,
            clouds_from: 0.75,
            falling_hours: 4.0,
            stays_below: 0.15,
            freezes: 273.0,
            hides: 0.1,
            in_belts: 0.0,
            deck: Deck {
                base: 300.0,
                dry: 2500.0,
                sheet: 300.0,
                heap: 1700.0,
                tower: 7000.0,
            },
            drops: Drops::WATER,
            lightning: Lightning::WATER,
        }
    }

    /// Dust of a dry planet.
    pub fn dust() -> Self {
        Self {
            name: "dust".into(),
            source: Source::Blown {
                over: 12.0,
                lifts: 1.5e-3,
            },
            holds: 0.0,
            each_degree: 0.0,
            heat: 0.0,
            clouds_from: 1.0,
            falling_hours: 60.0,
            stays_below: 0.0,
            freezes: 0.0,
            hides: 4.0e-3,
            in_belts: 0.0,
            deck: Deck {
                base: 0.0,
                dry: 0.0,
                sheet: 1500.0,
                heap: 1500.0,
                tower: 0.0,
            },
            drops: Drops::WATER,
            lightning: Lightning::WATER,
        }
    }

    /// The share of what falls that is snow at `warmth` (K).
    pub(crate) fn snows(&self, warmth: f64) -> f64 {
        (0.5 * (self.freezes - warmth) + 0.5).clamp(0.0, 1.0)
    }

    /// The most vapour the lower air can hold over `ground` (kg/m²) when it is
    /// `colder` than where it is warmest (K).
    pub(crate) fn most(&self, ground: &Ground, colder: f64) -> f64 {
        let less = self.each_degree * colder + ground.height.max(0.0) / VAPOUR_HEIGHT;
        // Not even the warmest air holds many times what it does where the sun
        // warms it most.
        self.holds * (-less).min(3.0).exp()
    }
}

/// What the weather is pulled towards. The defaults are Earth's.
#[derive(Clone, Debug, PartialEq)]
pub struct Climate {
    pub sun: Sun,
    /// How thick the lower, cooler air is where the sun warms it most and where
    /// least, m.
    pub low_at_warmest: f64,
    pub low_at_coldest: f64,
    /// Days in which the sun and the night sky bring it back there.
    pub warming_days: f64,
    /// Heat that the air loses to space and that only its clouds give back, W/m²
    /// where the sun warms it most. It is less where the air is colder and
    /// drier. This keeps the rain going: on Earth it is as much heat as 2.7 mm
    /// a day free.
    pub loses: f64,
    /// Days in which what lies below gives the lower wind its own, and in which
    /// the upper wind loses its speed by itself.
    pub ground_days: f64,
    pub aloft_days: f64,
    pub below: Stream,
    /// K by which dry ground gets warmer by day and colder by night than its mean,
    /// under a clear sky where the sun is overhead at noon ([`Day`](crate::Day)).
    /// From its coldest to its warmest hour it is 1.1 of that.
    pub swings: f64,
    /// How much colder the lower air is for each metre that it is thicker (K).
    pub colder: f64,
    /// Up to [`SUBSTANCES`] of them.
    pub substances: Vec<Substance>,
    /// How many of the lows and highs are strong: 0 none, 1 Earth's winter.
    pub storminess: f64,
    /// m from one to the next, how hard the strongest are pushed (m/s²), and
    /// for how many days on average.
    pub storm_size: f64,
    pub storm_push: f64,
    pub storm_days: f64,
}

impl Default for Climate {
    fn default() -> Self {
        Self {
            sun: Sun::Turns(0.0),
            low_at_warmest: 2000.0,
            low_at_coldest: 6500.0,
            warming_days: 12.0,
            loses: 120.0,
            ground_days: 3.0,
            aloft_days: 12.0,
            below: Stream::default(),
            swings: 16.0,
            colder: 0.009,
            substances: vec![Substance::water()],
            storminess: 0.6,
            storm_size: 3.0e6,
            storm_push: 7.0e-4,
            storm_days: 3.5,
        }
    }
}

impl Climate {
    /// How little the sun warms the air at `up`: 0 most, 1 least.
    pub(crate) fn shade(&self, planet: &Planet, up: V3) -> f64 {
        match self.sun {
            Sun::Turns(overhead) => {
                let off = (dot(planet.axis, up) - overhead) / (1.0 + overhead.abs());
                off * off
            }
            Sun::Stays(sun) => 1.0 - dot(sun, up).max(0.0),
        }
    }

    /// How high the lower air's top is pulled to in that `shade`, m.
    fn top_at(&self, shade: f64) -> f64 {
        self.low_at_warmest + (self.low_at_coldest - self.low_at_warmest) * shade
    }

    /// How high it is pulled to in each direction of `ups`, m. That leaves both
    /// layers some air.
    pub(crate) fn tops(&self, planet: &Planet, ups: &[V3], held: &Held, tops: &mut Vec<f64>) {
        tops.clear();
        tops.extend(ups.iter().enumerate().map(|(cell, up)| {
            let top = self.top_at(self.shade(planet, *up)) + held.at(cell);
            top.clamp(THIN * planet.air, (1.0 - THIN) * planet.air)
        }));
    }

    /// K that the lower air is colder than where it is warmest, when its top is
    /// `top` metres over the sea: the higher that is, the colder it is.
    pub(crate) fn colder_at(&self, top: f64) -> f64 {
        self.colder * (top - self.low_at_warmest)
    }

    /// The substances with their places in a cell's numbers.
    pub(crate) fn carried(&self) -> impl Iterator<Item = (usize, &Substance)> {
        self.substances.iter().take(SUBSTANCES).enumerate()
    }
}

/// The ground under a cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ground {
    /// Metres over the sea, its mean in the cell.
    pub height: f64,
    /// How much of it always gives what rises: 1 the sea, or the deep gas of a
    /// planet without a surface, 0 land.
    pub wet: f64,
    /// How much loose dust or sand wind can lift from it: 1 a desert, 0 none.
    pub loose: f64,
    /// Rain that the soil of the rest takes before more runs off, kg/m² (mm of
    /// water). 0: the weather leaves nothing there.
    pub soaks: f64,
    /// How full of that it is before any weather, 0 to 1.
    pub moist: f64,
}

impl Ground {
    pub const SEA: Self = Self {
        height: 0.0,
        wet: 1.0,
        loose: 0.0,
        soaks: 0.0,
        moist: 0.0,
    };

    /// How high it stands in the way of the lower air, m. The highest leave
    /// some of that over them.
    pub(crate) fn in_the_way(&self) -> f64 {
        const HIGHEST: f64 = 1200.0;
        HIGHEST * (1.0 - (-self.height.max(0.0) / HIGHEST).exp())
    }
}

/// kg/m² (mm of water) of each substance.
pub type Amounts = [f64; SUBSTANCES];

/// The last step, an hour of it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Now {
    pub rises: Amounts,
    pub falls: Amounts,
    pub grows: Amounts,
}

impl Now {
    /// What `moved` in so many `seconds`.
    pub fn of(moved: &Moved, seconds: f64) -> Self {
        let an_hour = |amounts: Amounts| amounts.map(|v| v * 3600.0 / seconds);
        Self {
            rises: an_hour(moved.risen.map(|v| v.max(0.0))),
            falls: an_hour(moved.fallen),
            grows: an_hour(moved.condensed),
        }
    }
}

/// What one step moved in a cell.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Moved {
    pub risen: Amounts,
    pub fallen: Amounts,
    /// Below 0 what dissolved.
    pub condensed: Amounts,
    /// J/m² that this freed.
    pub heat: f64,
}

/// What the hour of the day does over a cell.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hour {
    /// How much the sun shines, of its mean of a day.
    pub shines: f64,
    /// K that the air which the ground stirs is warmer than in that.
    pub stirs: f64,
}

/// Air that rises off ground this much warmer than usual (K) goes up in towers,
/// which rain out in an hour or two: so many times as fast as sheets of cloud.
const TOWERS: f64 = 5.0;
const TOWERS_RAIN: f64 = 4.0;
/// How much more wind they bring to the ground, as a share of it.
const GUSTS: f64 = 0.3;
/// Of what that ground is warmer, how much colder the air gets that rises off it
/// than the mean of what it rises through.
const RISES_PAST: f64 = 0.4;

/// `seconds` of it in one cell, `up` from the planet's centre, where the lower
/// air's top is pulled `towards` a height and `belt` is as [`Held::belt`] has it.
pub(crate) fn step(
    planet: &Planet,
    climate: &Climate,
    ground: &Ground,
    (up, towards, belt): (V3, f64, f64),
    hour: Hour,
    (air, soil): (&mut Air, &mut Soil),
    seconds: f64,
) -> Moved {
    let part = |time: f64| 1.0 - (-seconds / time).exp();
    let top = air.thick[0] + ground.in_the_way();
    rise(air, (top - towards) * part(climate.warming_days * DAY));
    // Air that gets colder sinks out of the upper layer.
    let loses = climate.loses * (1.0 - climate.shade(planet, up)).max(0.0);
    rise(air, -loses * seconds * planet.lifted());
    // A layer that is nearly gone mixes with the other within hours.
    let mixes = |thick: f64| (THIN * planet.air - thick).max(0.0) * part(3.0 * 3600.0);
    rise(air, mixes(air.thick[1]) - mixes(air.thick[0]));

    let below = scale(climate.below.over(planet, up), air.thick[0]);
    air.flow[0] = add(
        air.flow[0],
        scale(sub(below, air.flow[0]), part(climate.ground_days * DAY)),
    );
    air.flow[1] = scale(air.flow[1], 1.0 - part(climate.aloft_days * DAY));

    let mut moved = Moved::default();
    let towers = (hour.stirs / TOWERS).min(1.0);
    let colder = climate.colder_at(air.thick[0] + ground.in_the_way());
    let past = sub(air.flow[0], below);
    let wind = dot(past, past).sqrt() / air.thick[0];
    let warmth = planet.warmth(colder, ground);
    let (land, loose) = (ground.soil(), ground.loose * soil.bare(ground));
    for (i, substance) in climate.carried() {
        let most = substance.most(ground, colder);
        match substance.source {
            Source::Rises(days) => {
                // Some rises in still air too.
                let fills = part(days * DAY * 10.0 / (wind + 2.0));
                // The sea is as warm as the climate has it. What it gives to air
                // that is colder becomes cloud there.
                let sea = substance.most(ground, climate.colder_at(towards));
                let gives = (sea - air.vapour[i]).max(0.0) * fills;
                // Where the deep gas sinks it takes some down, and brings less.
                let comes = 1.0 + substance.in_belts * belt;
                let sinks = air.vapour[i] * fills * (1.0 - comes).max(0.0);
                moved.risen[i] = (gives * comes - sinks) * ground.wet;
                if land > 0.0 {
                    moved.risen[i] += land * soil.gives(i, ground, gives * hour.shines);
                }
                air.vapour[i] += moved.risen[i];
            }
            Source::Blown { over, lifts } => {
                // What rises off warm ground brings down gusts.
                let gusts = wind * (1.0 + GUSTS * towers);
                let past = ((gusts / over).powi(2) - 1.0).max(0.0) / 3.0;
                moved.risen[i] = lifts * past * loose * seconds / 3600.0;
                air.cloud[i] += moved.risen[i];
            }
        }

        // More than the air holds becomes cloud; a cloud in dry air is vapour
        // again. What that does to the air, `warm` sees to.
        if substance.holds > 0.0 {
            let most = most * (-substance.each_degree * RISES_PAST * hour.stirs).exp();
            let over = air.vapour[i] - most;
            let condenses = if over > 0.0 {
                over * part(3600.0)
            } else if air.cloud[i] < LEAST_CLOUD * substance.holds {
                // All of it: a machine is slow with numbers that are nearly
                // nothing.
                -air.cloud[i]
            } else {
                over.max(-air.cloud[i]) * part(3.0 * 3600.0)
            };
            air.vapour[i] -= condenses;
            air.cloud[i] += condenses;
            moved.condensed[i] = condenses;
            moved.heat += condenses * substance.heat;
        }

        moved.fallen[i] = (air.cloud[i] - substance.stays_below).max(0.0)
            * part(substance.falling_hours * 3600.0 / (1.0 + TOWERS_RAIN * towers));
        air.cloud[i] -= moved.fallen[i];
        if land > 0.0 && matches!(substance.source, Source::Rises(_)) {
            soil.takes((i, substance), ground, moved.fallen[i], warmth, seconds);
        }
    }
    moved
}

/// Of all the air, what a layer keeps at least.
const LEAST: f64 = 0.03;

/// What keeps the two layers a fluid whatever the winds did in the last step. A
/// layer that they emptied is filled from the other, and goes with it. A wind
/// that is much faster than waves tears into eddies: it goes no faster than
/// `fastest` m/s. Neither happens on a planet with a name.
pub(crate) fn mend(air: &mut Air, fastest: f64) {
    let least = LEAST * (air.thick[0] + air.thick[1]);
    for l in 0..2 {
        let missing = least - air.thick[l];
        if missing > 0.0 {
            let wind = air.wind(1 - l);
            air.thick = [least; 2];
            air.thick[1 - l] = least / LEAST - least;
            air.flow = air.thick.map(|thick| scale(wind, thick));
        }
    }
    for l in 0..2 {
        let speed = dot(air.flow[l], air.flow[l]).sqrt() / air.thick[l];
        if speed > fastest {
            air.flow[l] = scale(air.flow[l], fastest / speed);
        }
    }
}

/// The `heat` of what condensed in each cell (J/m²) lifts air into the upper
/// layer, below 0 the cold of what dissolved lets it sink. Rising air spreads
/// over the cells around: one alone would draw in all the water near it.
pub(crate) fn warm(
    grid: &Grid,
    planet: &Planet,
    heat: &mut Vec<f64>,
    spread: &mut Vec<f64>,
    air: &mut [Air],
) {
    for _ in 0..2 {
        grid.soften(heat, spread);
        std::mem::swap(heat, spread);
    }
    for (air, heat) in air.iter_mut().zip(heat) {
        rise(air, *heat * planet.lifted());
    }
}

/// Moves `metres` of air from the lower layer to the upper one with its wind.
/// Each keeps some.
pub(crate) fn rise(air: &mut Air, metres: f64) {
    let least = LEAST * (air.thick[0] + air.thick[1]);
    let metres = metres.clamp(
        least.min(air.thick[1]) - air.thick[1],
        air.thick[0] - least.min(air.thick[0]),
    );
    let from = usize::from(metres < 0.0);
    let taken = scale(air.flow[from], metres.abs() / air.thick[from]);
    air.thick[0] -= metres;
    air.thick[1] += metres;
    air.flow[from] = sub(air.flow[from], taken);
    air.flow[1 - from] = add(air.flow[1 - from], taken);
}
