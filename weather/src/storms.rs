//! Where lows and highs begin.
//!
//! On a planet they grow out of the jets, from differences smaller than a cell
//! of this grid. So the model starts them there, as models of the upper air do
//! (Vallis and others 2004 stir theirs so): a push that turns the air about a
//! place for a few days, and goes along with it. What becomes of it is up to
//! the air: how it winds the warm and the cold round itself, what it draws in,
//! and where it rains.

use crate::grid::Grid;
use crate::math::{V3, add, cross, dot, length, level, scale, unit};
use crate::physics::Climate;
use crate::weather::{Air, Planet};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Storm {
    /// Direction from the planet's centre.
    pub at: V3,
    /// Seconds since it began, and until it ends.
    pub age: f64,
    pub life: f64,
    /// m, where its wind is strongest.
    pub radius: f64,
    /// m/s² there, below 0 for a high.
    pub push: f64,
}

/// A row of numbers that look random: the same for the same seed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dice(pub u64);

impl Dice {
    /// 0 to 1.
    pub fn roll(&mut self) -> f64 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

const DAY: f64 = 86_400.0;
/// How long a storm is pushed, of the climate's mean: the shortest, and how much
/// longer the longest.
const LIFE: [f64; 2] = [0.57, 0.86];

/// How many there are at once on the whole planet.
fn at_once(climate: &Climate, planet: &Planet) -> f64 {
    let whole = 4.0 * std::f64::consts::PI * planet.radius * planet.radius;
    0.6 * whole / (climate.storm_size * climate.storm_size)
}

pub(crate) fn step(
    grid: &Grid,
    planet: &Planet,
    climate: &Climate,
    storms: &mut Vec<Storm>,
    dice: &mut Dice,
    air: &mut [Air],
    seconds: f64,
) {
    storms.retain_mut(|storm| {
        storm.age += seconds;
        // The wind of all the air there takes it along.
        let there = &air[grid.at(storm.at)];
        let wind = scale(
            add(there.flow[0], there.flow[1]),
            1.0 / (there.thick[0] + there.thick[1]),
        );
        storm.at = unit(add(storm.at, scale(wind, seconds / planet.radius)));
        storm.age < storm.life
    });
    let mean_life = climate.storm_days * DAY;
    if climate.storminess > 0.0 && dice.roll() < at_once(climate, planet) * seconds / mean_life {
        let height = 2.0 * dice.roll() - 1.0;
        let angle = std::f64::consts::TAU * dice.roll();
        let across = (1.0 - height * height).sqrt();
        let at = [across * angle.cos(), height, across * angle.sin()];
        // Most where the cold and the warm air meet and the planet turns them.
        let sine = dot(planet.axis, at);
        let shade = climate.shade(planet, at).clamp(0.0, 1.0);
        let likely = 4.0 * sine.abs().min(1.0) * shade.sqrt() * (1.0 - shade);
        if dice.roll() < likely {
            let low = dice.roll() < 0.6;
            let strength =
                climate.storminess * (0.4 + 0.6 * dice.roll()) * if low { 1.0 } else { -0.5 };
            storms.push(Storm {
                at,
                age: 0.0,
                life: (LIFE[0] + LIFE[1] * dice.roll()) * climate.storm_days * DAY,
                radius: climate.storm_size
                    * (0.2 + 0.15 * dice.roll())
                    * if low { 1.0 } else { 1.4 },
                push: strength * climate.storm_push,
            });
        }
    }
    for storm in storms.iter() {
        let swing = (std::f64::consts::PI * storm.age / storm.life).sin();
        // Lows turn with the planet, so the other way in the south.
        let turns = dot(planet.axis, storm.at).signum() * planet.turning.signum();
        let push = storm.push * swing * turns * seconds;
        let near = (3.0 * storm.radius / planet.radius).min(1.5).cos();
        for (cell, air) in air.iter_mut().enumerate() {
            let up = grid.up[cell];
            if dot(up, storm.at) < near {
                continue;
            }
            let about = cross(storm.at, up);
            let far = planet.radius * length(about) / storm.radius;
            // A round wind, strongest at the radius, that pushes no air together.
            let push = scale(
                about,
                planet.radius / storm.radius * push * (0.5 - 0.5 * far * far).exp(),
            );
            for l in 0..2 {
                air.flow[l] = level(add(air.flow[l], scale(push, air.thick[l])), up);
            }
        }
    }
}
