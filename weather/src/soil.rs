//! The ground remembers the weather: rain wets it, the sun dries it, snow lies
//! on it and melts.

use crate::math::V3;
use crate::physics::{Amounts, Climate, Ground, SUBSTANCES, Source, Substance};
use crate::weather::Weather;

const DAY: f64 = 86_400.0;
/// kg/m² that the top of a soil takes: a shower wets it, a dry day dries it.
const TOP: f64 = 5.0;
/// Days in which that sinks into dry soil.
const SINKS: f64 = 2.0;
/// How full soil has to be to give as much as a sea (Manabe, 1969).
const GIVES_ALL: f64 = 0.75;
/// kg/m² of snow that hide two thirds of the ground.
const HIDES: f64 = 10.0;
/// kg/m² of snow that melt in a day for each degree over freezing.
const MELTS: f64 = 4.0;
/// Of what wet ground gives, what snow does: it is cold, and so is the air that
/// lies on it.
const SNOW_GIVES: f64 = 0.2;
/// kg/m² of snow over which it flows away as ice.
const MOST_SNOW: f64 = 2000.0;
/// kg/m² of snow that a planet begins with for each degree under freezing, and
/// at most: what a winter leaves, which is longer than weather settles.
const WINTER: f64 = 5.0;
const MOST_IN_WINTER: f64 = 200.0;

/// What the weather left in the soil of a cell and on it: kg over a square
/// metre of that soil (mm of water), of each substance.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Soil {
    /// In its top, which a shower wets and a dry day dries.
    pub top: Amounts,
    /// Below that, where it stays for weeks.
    pub deep: Amounts,
    /// What lies on it as snow.
    pub snow: Amounts,
}

/// What the ground is like after the weather that was.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Lies {
    /// The share of the cell that is soil: 0 a sea.
    pub land: f64,
    /// How wet the top of that is, 0 to 1.
    pub wet: f64,
    /// kg/m² of snow on it.
    pub snow: f64,
}

impl Ground {
    /// The share of it that is soil.
    pub(crate) fn soil(&self) -> f64 {
        if self.soaks > 0.0 {
            1.0 - self.wet
        } else {
            0.0
        }
    }

    /// kg/m² that the top of its soil takes.
    fn top(&self) -> f64 {
        TOP.min(self.soaks)
    }
}

impl Soil {
    /// As it is before any weather, where the sun keeps it at `warmth` (K).
    pub(crate) fn of(ground: &Ground, climate: &Climate, warmth: f64) -> Self {
        let mut soil = Self::default();
        for (i, substance) in climate.carried() {
            if ground.soil() > 0.0 && matches!(substance.source, Source::Rises(_)) {
                soil.deep[i] = ground.moist * ground.soaks;
                let cold = (substance.freezes - warmth).max(0.0);
                soil.snow[i] = (WINTER * cold).min(MOST_IN_WINTER);
            }
        }
        soil
    }

    /// The same in `ground` of another kind, as full as it was in `was`. None
    /// where that took nothing.
    pub(crate) fn moved(&self, was: &Ground, ground: &Ground) -> Option<Self> {
        if was.soaks == 0.0 {
            return None;
        }
        let more = |was: f64, is: f64| move |v: f64| v * is / was;
        Some(Self {
            top: self.top.map(more(was.top(), ground.top())),
            deep: self.deep.map(more(was.soaks, ground.soaks)),
            snow: self.snow,
        })
    }

    /// The share of it under snow, that is wet on top, and that gives from
    /// below.
    fn shares(&self, i: usize, ground: &Ground) -> [f64; 3] {
        let snow = 1.0 - (-self.snow[i] / HIDES).exp();
        let wet = (1.0 - snow) * (self.top[i] / ground.top()).min(1.0);
        let deep = self.deep[i] / (GIVES_ALL * ground.soaks);
        [snow, wet, (1.0 - snow - wet) * deep.min(1.0)]
    }

    /// The share of loose ground that is dry and bare, so that wind can lift it.
    pub(crate) fn bare(&self, ground: &Ground) -> f64 {
        if ground.soil() == 0.0 {
            return 1.0;
        }
        let covered = |i| {
            let [snow, wet, _] = self.shares(i, ground);
            snow + wet
        };
        1.0 - (0..SUBSTANCES).map(covered).fold(0.0, f64::max)
    }

    /// How much of what a sea gives it gives now, 0 to 1.
    pub(crate) fn gives_now(&self, ground: &Ground) -> f64 {
        if ground.soil() == 0.0 {
            return 0.0;
        }
        let gives = |i| {
            let [snow, wet, deep] = self.shares(i, ground);
            SNOW_GIVES * snow + wet + deep
        };
        (0..SUBSTANCES).map(gives).fold(0.0, f64::max)
    }

    /// kg/m² that rise from it where a sea would give `most`.
    pub(crate) fn gives(&mut self, i: usize, ground: &Ground, most: f64) -> f64 {
        let [snow, wet, deep] = self.shares(i, ground);
        let shares = [SNOW_GIVES * snow, wet, deep];
        let stores = [&mut self.snow[i], &mut self.top[i], &mut self.deep[i]];
        let mut risen = 0.0;
        for (store, share) in stores.into_iter().zip(shares) {
            let part = (most * share).min(*store);
            *store -= part;
            risen += part;
        }
        risen
    }

    /// `falls` kg/m² of a substance on it, and what was there sinks and melts in
    /// `seconds` of `warmth` (K). Returns what it cannot keep.
    pub(crate) fn takes(
        &mut self,
        (i, substance): (usize, &Substance),
        ground: &Ground,
        falls: f64,
        warmth: f64,
        seconds: f64,
    ) -> f64 {
        let (top, deep, snow) = (&mut self.top[i], &mut self.deep[i], &mut self.snow[i]);
        let frozen = falls * substance.snows(warmth);
        *snow += frozen;
        let flows = (*snow - MOST_SNOW).max(0.0);
        let degrees = (warmth - substance.freezes).max(0.0);
        let melts = (MELTS * degrees * seconds / DAY).min(*snow - flows);
        *snow -= flows + melts;
        *top += falls - frozen + melts;
        // What is too much for the top goes down at once, the rest as there is
        // room for it.
        let room = (1.0 - *deep / ground.soaks).max(0.0);
        let sinks = *top * room * (1.0 - (-seconds / (SINKS * DAY)).exp());
        let sinks = sinks.max(*top - ground.top());
        *top -= sinks;
        *deep += sinks;
        let runs = (*deep - ground.soaks).max(0.0);
        *deep -= runs;
        flows + runs
    }
}

impl Weather {
    /// What the weather left on the ground of `cell`.
    pub fn lies(&self, cell: usize) -> Lies {
        let (soil, ground) = (&self.soil[cell], &self.ground[cell]);
        if ground.soil() == 0.0 {
            return Lies::default();
        }
        let wet = soil.top.iter().sum::<f64>() / ground.top();
        Lies {
            land: ground.soil(),
            wet: wet.min(1.0),
            snow: soil.snow.iter().sum(),
        }
    }

    /// The soil of `cell` before any weather.
    pub(crate) fn soil_before(&self, cell: usize) -> Soil {
        let (climate, ground) = (&self.climate, &self.ground[cell]);
        let colder = climate.colder_at(self.tops[cell]);
        Soil::of(ground, climate, self.planet.warmth(colder, ground))
    }

    /// The soil goes on as it is in `other`, whose cells may have another size.
    pub(crate) fn soil_from(&mut self, other: &Self) {
        for (cell, up) in self.grid.up.iter().enumerate() {
            let near = other.grid.at(*up);
            let (was, is) = (&other.ground[near], &self.ground[cell]);
            // Otherwise it stays as it begins.
            if let Some(soil) = other.soil[near].moved(was, is) {
                self.soil[cell] = soil;
            }
        }
    }

    /// The soil towards `up` from the planet's centre.
    pub fn soil(&self, up: V3) -> &Soil {
        &self.soil[self.grid.at(up)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIELD: Ground = Ground {
        height: 0.0,
        wet: 0.0,
        loose: 1.0,
        soaks: 100.0,
        moist: 0.2,
    };
    const HOUR: f64 = 3600.0;

    fn whole(soil: &Soil) -> f64 {
        soil.top[0] + soil.deep[0] + soil.snow[0]
    }

    /// Hours of `falls` kg/m² each at `warmth`, over air that takes `dries` from
    /// a sea. Nothing is lost on the way.
    fn hours(soil: &mut Soil, hours: usize, [falls, dries]: [f64; 2], warmth: f64) -> f64 {
        let water = Substance::water();
        let (before, mut moved) = (whole(soil), 0.0);
        let mut runs = 0.0;
        for _ in 0..hours {
            moved += falls - soil.gives(0, &FIELD, dries);
            runs += soil.takes((0, &water), &FIELD, falls, warmth, HOUR);
        }
        assert!((whole(soil) - before - moved + runs).abs() < 1e-9);
        assert!(
            [soil.top[0], soil.deep[0], soil.snow[0]]
                .iter()
                .all(|v| *v >= 0.0)
        );
        runs
    }

    #[test]
    fn a_shower_wets_the_top_and_a_dry_day_dries_it() {
        let mut soil = Soil::of(&FIELD, &Climate::default(), 290.0);
        assert_eq!(soil.bare(&FIELD), 1.0);
        assert_eq!(hours(&mut soil, 3, [2.0, 0.0], 290.0), 0.0);
        assert!(soil.bare(&FIELD) < 0.1, "{soil:?}");
        hours(&mut soil, 36, [0.0, 0.2], 290.0);
        assert!(soil.bare(&FIELD) > 0.8, "{soil:?}");
        // What sank is still there.
        assert!(soil.deep[0] > 20.0, "{soil:?}");
    }

    #[test]
    fn full_ground_lets_the_rain_run_off_and_dry_ground_gives_little() {
        let mut soil = Soil::of(&FIELD, &Climate::default(), 290.0);
        let runs = hours(&mut soil, 100, [2.0, 0.0], 290.0);
        assert!((runs - (200.0 - 80.0 - TOP)).abs() < 1.0, "{runs}");
        assert!((soil.gives(0, &FIELD, 0.1) - 0.1).abs() < 1e-9);
        // Months without rain.
        hours(&mut soil, 4000, [0.0, 0.2], 290.0);
        assert!(soil.gives(0, &FIELD, 0.1) < 0.01, "{soil:?}");
    }

    #[test]
    fn snow_lies_until_it_is_warm() {
        let mut soil = Soil::of(&FIELD, &Climate::default(), 290.0);
        hours(&mut soil, 40, [1.0, 0.0], 260.0);
        hours(&mut soil, 200, [0.0, 0.0], 268.0);
        assert!((soil.snow[0] - 40.0).abs() < 1e-9, "{soil:?}");
        assert!(soil.bare(&FIELD) < 0.05);
        // 40 kg at 20 a day.
        hours(&mut soil, 47, [0.0, 0.0], 278.0);
        assert!(soil.snow[0] > 0.0 && soil.top[0] > 1.0, "{soil:?}");
        hours(&mut soil, 2, [0.0, 0.0], 278.0);
        assert_eq!(soil.snow[0], 0.0);
        // However long it snows, there is an end to it.
        hours(&mut soil, 3000, [1.0, 0.0], 230.0);
        assert_eq!(soil.snow[0], MOST_SNOW);
    }
}
