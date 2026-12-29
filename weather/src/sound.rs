//! What a planet has to be for the model to hold, so that any numbers an author
//! writes are weather.

use crate::math::{length, scale};
use crate::physics::{SUBSTANCES, Source, Sun};
use crate::worlds::World;

const DAY: f64 = 86_400.0;
/// Of all the air, how thin either layer is pulled to at least.
const THINNEST: f64 = 0.1;
/// Of all the air, what may rise as all vapour becomes cloud. More, and a cloud
/// would draw in air faster than the wind can bring it.
const MOST_LIFTED: f64 = 0.4;
/// Of the planet's radius, how thick its air is at most.
const SHALLOW: f64 = 0.03;
/// Of the speed of the waves, how fast what lies below may stream.
const STREAMS: f64 = 0.7;

/// `v` from `least` to `most`; what is no number is the least.
fn within(v: &mut f64, least: f64, most: f64) {
    *v = if v.is_nan() {
        least
    } else {
        v.clamp(least, most)
    };
}

impl World {
    /// The nearest planet to this one that the model can compute.
    pub fn sound(mut self) -> Self {
        let (planet, climate) = (&mut self.planet, &mut self.climate);
        within(&mut planet.radius, 1.0e6, 1.0e9);
        within(&mut planet.turning, -1.0e-3, 1.0e-3);
        let long = length(planet.axis);
        planet.axis = if long > 1.0e-6 && long.is_finite() {
            scale(planet.axis, 1.0 / long)
        } else {
            [0.0, 1.0, 0.0]
        };
        // Its air is thin beside it: winds blow round the planet, not up.
        within(&mut planet.air, 1.0e3, SHALLOW * planet.radius);
        within(&mut planet.gravity, 0.01, 1.0e3);
        within(&mut planet.weight, 1.0e-4, 1.0e3);
        within(&mut planet.heat, 100.0, 2.0e4);
        within(&mut planet.warmest, 1.0, 5.0e3);
        within(
            &mut planet.warmer,
            0.01 * planet.warmest,
            0.5 * planet.warmest,
        );

        match &mut climate.sun {
            Sun::Turns(overhead) => within(overhead, -1.0, 1.0),
            Sun::Stays(sun) => {
                let long = length(*sun);
                if long > 1.0e-6 && long.is_finite() {
                    *sun = scale(*sun, 1.0 / long);
                } else {
                    climate.sun = Sun::Turns(0.0);
                }
            }
        }
        let layer = [THINNEST * planet.air, (1.0 - THINNEST) * planet.air];
        within(&mut climate.low_at_warmest, layer[0], layer[1]);
        within(&mut climate.low_at_coldest, layer[0], layer[1]);
        for days in [
            &mut climate.warming_days,
            &mut climate.ground_days,
            &mut climate.aloft_days,
        ] {
            within(days, 0.05, 1.0e5);
        }
        // The sun can still hold up most of what it cools.
        let sinks = planet.lifted() * climate.warming_days * DAY;
        within(&mut climate.loses, 0.0, 0.5 * planet.air / sinks);
        // The two layers slip over what lies below slower than their waves go:
        // faster, and it would tear them apart.
        let slips = STREAMS * planet.wave_speed();
        within(&mut climate.below.equator, -slips, slips);
        within(&mut climate.below.belts, -0.5 * slips, 0.5 * slips);
        within(&mut climate.below.reach, 0.0, 3.0);
        within(&mut climate.below.pairs, 0.0, 12.0);
        // It stays warmer than nothing.
        within(&mut climate.swings, 0.0, 0.5 * planet.warmest);
        within(&mut climate.colder, 0.0, 0.9 * planet.warmest / planet.air);

        within(&mut climate.storminess, 0.0, 1.0);
        within(
            &mut climate.storm_size,
            planet.radius / 8.0,
            planet.radius * 4.0,
        );
        within(&mut climate.storm_days, 0.1, 1.0e3);
        let fastest = 1.3 * planet.wave_speed();
        let longest = climate.storm_days * DAY;
        within(&mut climate.storm_push, 0.0, fastest / longest);

        climate.substances.truncate(SUBSTANCES);
        let several = climate.substances.len().max(1) as f64;
        for substance in &mut climate.substances {
            match &mut substance.source {
                Source::Rises(days) => within(days, 0.05, 1.0e5),
                Source::Blown { over, lifts } => {
                    within(over, 0.1, 1.0e3);
                    within(lifts, 0.0, 10.0);
                }
            }
            within(&mut substance.holds, 0.0, 1.0e5);
            within(&mut substance.each_degree, 0.0, 1.0);
            let lifted = substance.holds * planet.lifted();
            let most = MOST_LIFTED * planet.air / several / lifted.max(1.0e-12);
            within(&mut substance.heat, 0.0, most.min(1.0e8));
            within(&mut substance.clouds_from, 0.0, 1.0);
            within(&mut substance.falling_hours, 0.1, 1.0e5);
            within(&mut substance.stays_below, 0.0, 1.0e4);
            within(&mut substance.freezes, 0.0, 1.0e4);
            within(&mut substance.hides, 1.0e-6, 1.0e4);
            within(&mut substance.in_belts, -1.0, 1.0);
            let deck = &mut substance.deck;
            for height in [
                &mut deck.base,
                &mut deck.dry,
                &mut deck.sheet,
                &mut deck.heap,
                &mut deck.tower,
            ] {
                within(height, 0.0, 1.0e6);
            }
        }
        within(&mut self.ground.height, -1.0e4, 1.0e4);
        within(&mut self.ground.wet, 0.0, 1.0);
        within(&mut self.ground.loose, 0.0, 1.0);
        within(&mut self.ground.soaks, 0.0, 1.0e4);
        within(&mut self.ground.moist, 0.0, 1.0);
        self
    }
}
