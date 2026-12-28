//! What makes the weather: the sun heats the tropics, the ground slows the
//! wind, water rises from the sea, becomes cloud and falls as rain.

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
            aloft_days: 40.0,
            holds: 50.0,
            colder: 0.009,
            filling_days: 4.0,
            clouds_from: 0.55,
            raining_hours: 4.0,
            no_rain_below: 0.15,
            storminess: 0.6,
            storm_size: 3.0e6,
            storm_push: 7.0e-4,
        }
    }
}

/// What the ground is under a cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Exchange {
    /// Metres over the sea.
    pub height: f64,
    /// How much water there is to rise from it: 1 the sea, 0 bare rock.
    pub wet: f64,
}

/// What one step moved in a cell, mm.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Moved {
    pub risen: f64,
    pub rained: f64,
}

/// The most vapour the lower air can hold (mm) when it is `low` metres thick:
/// thick lower air is cold air.
pub(crate) fn holds(climate: &Climate, low: f64) -> f64 {
    let colder = climate.colder * (low - climate.low_at_equator);
    // 6.5% for each degree.
    climate.holds * (-0.065 * colder).exp()
}

/// The share of the sky that clouds hide where the lower air is so full
/// (Sundqvist's: a coarse cell is not the same everywhere).
pub(crate) fn hidden(climate: &Climate, full: f64) -> f64 {
    let left = (1.0 - full.min(1.0)) / (1.0 - climate.clouds_from);
    1.0 - left.clamp(0.0, 1.0).sqrt()
}

/// `seconds` of it in one cell.
pub(crate) fn step(
    climate: &Climate,
    planet: &Planet,
    ground: &Exchange,
    up: [f64; 3],
    air: &mut Air,
    seconds: f64,
) -> Moved {
    let sine = dot(planet.axis, up);
    let towards =
        climate.low_at_equator + (climate.low_at_poles - climate.low_at_equator) * sine * sine;
    let part = |time: f64| 1.0 - (-seconds / time).exp();
    rise(
        air,
        (air.thick[0] - towards) * part(climate.warming_days * DAY),
    );
    // A layer that is nearly gone mixes with the other within hours.
    let mixes = |thick: f64| (THIN - thick).max(0.0) * part(3.0 * 3600.0);
    rise(air, mixes(air.thick[1]) - mixes(air.thick[0]));

    air.flow[0] = scale(air.flow[0], 1.0 - part(climate.ground_days * DAY));
    air.flow[1] = scale(air.flow[1], 1.0 - part(climate.aloft_days * DAY));

    let mut moved = Moved::default();
    let most = holds(climate, air.thick[0]);
    let wind = dot(air.flow[0], air.flow[0]).sqrt() / air.thick[0];
    // Some rises in still air too.
    let fills = part(climate.filling_days * DAY * 10.0 / (wind + 2.0));
    // The sea fills the air as if it was as warm as the sea, or as itself.
    let sea = holds(climate, towards).min(most);
    moved.risen = (sea - air.vapour).max(0.0) * fills * ground.wet;
    air.vapour += moved.risen;

    // More than the air holds becomes cloud, and warms it; a cloud in dry air
    // is vapour again, and cools it.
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
    rise(air, condenses * planet.lifted_by_water());

    moved.rained =
        (air.cloud - climate.no_rain_below).max(0.0) * part(climate.raining_hours * 3600.0);
    air.cloud -= moved.rained;
    moved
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
