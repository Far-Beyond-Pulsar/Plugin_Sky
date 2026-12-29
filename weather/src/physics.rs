//! What makes the weather: the sun heats the tropics, the ground slows the
//! wind, water rises from the sea, becomes cloud and falls as rain.

use crate::grid::Grid;
use crate::math::{add, dot, scale, sub};
use crate::weather::{Air, Planet};

const DAY: f64 = 86_400.0;
/// mm that are no cloud any more.
const LEAST_CLOUD: f64 = 1.0e-6;
/// m, of a layer that the wind mixes with the other.
const THIN: f64 = 1000.0;

/// What the weather is pulled towards. The defaults are Earth's.
#[derive(Clone, Debug, PartialEq)]
pub struct Climate {
    /// How thick the lower, cooler air is at the equator and at the poles, m.
    pub low_at_equator: f64,
    pub low_at_poles: f64,
    /// Days in which the sun and the night sky bring it back there.
    pub warming_days: f64,
    /// Days in which the ground stops the wind, and in which the upper wind
    /// loses its speed by itself.
    pub ground_days: f64,
    pub aloft_days: f64,
    /// The most vapour that the warmest lower air holds, mm.
    pub holds: f64,
    /// How much colder the lower air is for each metre that it is thicker (K).
    pub colder: f64,
    /// Days in which the sea fills dry air over it, in a wind of 10 m/s.
    pub filling_days: f64,
    /// How full of vapour the air is when clouds begin, of what it can hold.
    pub clouds_from: f64,
    /// Hours in which a cloud rains out, and what it holds without rain (mm).
    pub raining_hours: f64,
    pub no_rain_below: f64,
    /// How many of the lows and highs are strong: 0 none, 1 Earth's winter.
    pub storminess: f64,
    /// m from one to the next, and how hard the strongest are pushed (m/s²).
    pub storm_size: f64,
    pub storm_push: f64,
}

impl Default for Climate {
    fn default() -> Self {
        Self {
            low_at_equator: 2500.0,
            low_at_poles: 7500.0,
            warming_days: 12.0,
            ground_days: 3.0,
            aloft_days: 12.0,
            holds: 50.0,
            colder: 0.009,
            filling_days: 2.0,
            clouds_from: 0.55,
            raining_hours: 4.0,
            no_rain_below: 0.15,
            storminess: 0.6,
            storm_size: 3.0e6,
            storm_push: 7.0e-4,
        }
    }
}

impl Climate {
    /// How high the lower air's top is pulled to where the sine of the latitude
    /// is `sine`, m.
    pub(crate) fn top_at(&self, sine: f64) -> f64 {
        self.low_at_equator + (self.low_at_poles - self.low_at_equator) * sine * sine
    }
}

/// The ground under a cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ground {
    /// Metres over the sea, its mean in the cell.
    pub height: f64,
    /// How much water there is to rise from it: 1 the sea, 0 bare rock.
    pub wet: f64,
}

impl Ground {
    pub const SEA: Self = Self {
        height: 0.0,
        wet: 1.0,
    };

    /// How high it stands in the way of the lower air, m. The highest leave
    /// some of that over them.
    pub(crate) fn in_the_way(&self) -> f64 {
        const HIGHEST: f64 = 1200.0;
        HIGHEST * (1.0 - (-self.height.max(0.0) / HIGHEST).exp())
    }
}

/// mm an hour.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Now {
    pub rain: f64,
    pub grows: f64,
}

/// What one step moved in a cell, mm.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Moved {
    pub risen: f64,
    pub rained: f64,
    /// Below 0 what dissolved.
    pub condensed: f64,
}

/// The most vapour the lower air can hold over `ground` (mm) when its top is
/// `top` metres over the sea: the higher that is, the colder it is.
pub(crate) fn holds(climate: &Climate, ground: &Ground, top: f64) -> f64 {
    // Most vapour is near the sea: this far up there is a third of it left.
    const VAPOUR_HEIGHT: f64 = 2200.0;
    let colder = climate.colder * (top - climate.low_at_equator);
    // 6.5% for each degree.
    climate.holds * (-0.065 * colder - ground.height.max(0.0) / VAPOUR_HEIGHT).exp()
}

/// `seconds` of it in one cell.
pub(crate) fn step(
    climate: &Climate,
    ground: &Ground,
    sine: f64,
    air: &mut Air,
    seconds: f64,
) -> Moved {
    let towards = climate.top_at(sine);
    let part = |time: f64| 1.0 - (-seconds / time).exp();
    let top = air.thick[0] + ground.in_the_way();
    rise(air, (top - towards) * part(climate.warming_days * DAY));
    // A layer that is nearly gone mixes with the other within hours.
    let mixes = |thick: f64| (THIN - thick).max(0.0) * part(3.0 * 3600.0);
    rise(air, mixes(air.thick[1]) - mixes(air.thick[0]));

    air.flow[0] = scale(air.flow[0], 1.0 - part(climate.ground_days * DAY));
    air.flow[1] = scale(air.flow[1], 1.0 - part(climate.aloft_days * DAY));

    let mut moved = Moved::default();
    let top = air.thick[0] + ground.in_the_way();
    let most = holds(climate, ground, top);
    let wind = dot(air.flow[0], air.flow[0]).sqrt() / air.thick[0];
    // Some rises in still air too.
    let fills = part(climate.filling_days * DAY * 10.0 / (wind + 2.0));
    // The sea fills the air as if it was as warm as the sea, or as itself.
    let sea = holds(climate, ground, towards).min(most);
    moved.risen = (sea - air.vapour).max(0.0) * fills * ground.wet;
    air.vapour += moved.risen;

    // More than the air holds becomes cloud; a cloud in dry air is vapour
    // again. What that does to the air, `warm` sees to.
    let over = air.vapour - most;
    let condenses = if over > 0.0 {
        over * part(3600.0)
    } else if air.cloud < LEAST_CLOUD {
        // All of it: a machine is slow with numbers that are nearly nothing.
        -air.cloud
    } else {
        over.max(-air.cloud) * part(3.0 * 3600.0)
    };
    air.vapour -= condenses;
    air.cloud += condenses;
    moved.condensed = condenses;

    moved.rained =
        (air.cloud - climate.no_rain_below).max(0.0) * part(climate.raining_hours * 3600.0);
    air.cloud -= moved.rained;
    moved
}

/// The heat of the water that `condensed` in each cell lifts air into the upper
/// layer, below 0 the cold of what dissolved lets it sink. Rising air spreads
/// over the cells around: one alone would draw in all the water near it.
pub(crate) fn warm(
    grid: &Grid,
    planet: &Planet,
    condensed: &mut Vec<f64>,
    spread: &mut Vec<f64>,
    air: &mut [Air],
) {
    for _ in 0..2 {
        spread.clear();
        spread.extend(grid.neighbours.iter().enumerate().map(|(cell, next)| {
            0.5 * condensed[cell]
                + 0.125
                    * next
                        .iter()
                        .map(|next| condensed[*next as usize])
                        .sum::<f64>()
        }));
        std::mem::swap(condensed, spread);
    }
    for (air, condensed) in air.iter_mut().zip(condensed) {
        rise(air, *condensed * planet.lifted_by_water());
    }
}

/// Moves `metres` of air from the lower layer to the upper one with its wind.
/// Each keeps some.
fn rise(air: &mut Air, metres: f64) {
    const LEAST: f64 = 300.0;
    let metres = metres.clamp(
        LEAST.min(air.thick[1]) - air.thick[1],
        air.thick[0] - LEAST.min(air.thick[0]),
    );
    let from = usize::from(metres < 0.0);
    let taken = scale(air.flow[from], metres.abs() / air.thick[from]);
    air.thick[0] -= metres;
    air.thick[1] += metres;
    air.flow[from] = sub(air.flow[from], taken);
    air.flow[1 - from] = add(air.flow[1 - from], taken);
}
