//! Day and night: how much warmer or colder than its mean of a day the ground
//! is at each hour, and what that does to the air over it.
//!
//! The rest of the model knows only the mean of a day. Whoever runs it says
//! where the sun is ([`Weather::day`]); as long as nobody does, every hour is
//! the mean.

use std::f64::consts::{FRAC_1_PI, FRAC_1_SQRT_2, FRAC_PI_4, TAU};

use crate::math::{V3, cross, dot, length, scale, sub};
use crate::physics::{self, Climate, Ground, Hour, Sun};
use crate::weather::{Planet, Weather};

/// Metres of air that get as much warmer or colder as the ground does: the
/// mean of a day that stirs more of it and a night that stirs less.
const STIRRED: f64 = 1000.0;
/// Of the warmth of a day, what goes into drying soil that is wet all through,
/// and what a closed sky keeps away by day and holds back by night.
const DRIES: f64 = 0.3;
const UNDER_CLOUD: f64 = 0.7;
/// Hours in which the air that warm ground stirs gets deep enough for towers.
const DEEPENS: f64 = 3.0;

/// Where the sun of a planet is at one moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Day {
    axis: V3,
    /// From the planet's centre.
    sun: V3,
    /// 1 where it is later in the day in the east, as on Earth, -1 where in the
    /// west.
    later: f64,
}

/// The sun at one place: how high it is at an hour (its sine) is `mean +
/// swing * cos(hour)`, and the hour is an angle, 0 at noon.
struct Course {
    mean: f64,
    swing: f64,
    hour: f64,
    /// The hour at which it sets. It rises as long before noon.
    sets: f64,
}

impl Course {
    /// What a day of sunshine is made of: its mean, and how much of it goes up
    /// and down once a day and twice, both highest at noon.
    fn waves(&self) -> [f64; 3] {
        let (a, b, h) = (self.mean, self.swing, self.sets);
        let once = a * h.sin() + b * (0.5 * h + 0.25 * (2.0 * h).sin());
        let twice = 0.5 * a * (2.0 * h).sin() + b * (0.5 * h.sin() + (3.0 * h).sin() / 6.0);
        [
            FRAC_1_PI * (a * h + b * h.sin()),
            2.0 * FRAC_1_PI * once,
            2.0 * FRAC_1_PI * twice,
        ]
    }
}

impl Day {
    /// The `sun` in that direction from the centre of `planet`. None where it is
    /// always the same day: on a planet that does not turn, or whose `climate` has
    /// it stay.
    pub fn new(planet: &Planet, climate: &Climate, sun: V3) -> Option<Self> {
        let long = length(sun);
        let goes = planet.turning != 0.0 && matches!(climate.sun, Sun::Turns(_));
        (goes && long > 1.0e-6 && long.is_finite()).then(|| Self {
            axis: planet.axis,
            sun: scale(sun, 1.0 / long),
            later: planet.turning.signum(),
        })
    }

    /// The same moment, some way on from `was`. A sun that goes round the other
    /// way than the planet's turning has it makes its mornings evenings.
    pub fn after(self, was: &Self) -> Self {
        // Radians in a frame. Less is no movement, and more is another time: a
        // day that is over in four seconds goes slower.
        const MOVES: std::ops::Range<f64> = 1.0e-7..0.03;
        let across = |v: V3| sub(v, scale(self.axis, dot(self.axis, v)));
        let (now, before) = (across(self.sun), across(was.sun));
        let past = dot(self.axis, cross(now, before)).atan2(dot(now, before));
        let later = if MOVES.contains(&past.abs()) {
            past.signum()
        } else {
            was.later
        };
        Self { later, ..self }
    }

    fn course(&self, up: V3) -> Course {
        let mean = dot(self.axis, self.sun) * dot(self.axis, up);
        let across = dot(self.sun, up) - mean;
        let along = self.later * dot(self.axis, cross(self.sun, up));
        let swing = across.hypot(along);
        Course {
            mean,
            swing,
            hour: along.atan2(across),
            sets: (-mean / swing.max(1.0e-9)).clamp(-1.0, 1.0).acos(),
        }
    }

    /// How much warmer than its mean of a day the ground is towards `up` from
    /// the planet's centre, as a share of what the climate [swings], below 0
    /// colder: 0.63 at a quarter past two and -0.47 as the sun rises, where it
    /// is overhead at noon. It is the warmth of ground that the sun heats from
    /// above, the solution of heat that goes down into it: each wave of the
    /// sunshine an eighth of itself late, and the quicker one smaller.
    ///
    /// [swings]: crate::Climate::swings
    pub fn warmer(&self, up: V3) -> f64 {
        let course = self.course(up);
        let [_, once, twice] = course.waves();
        once * (course.hour - FRAC_PI_4).cos()
            + FRAC_1_SQRT_2 * twice * (2.0 * course.hour - FRAC_PI_4).cos()
    }

    /// How much the sun shines there, of its mean of a day.
    pub fn shines(&self, up: V3) -> f64 {
        let course = self.course(up);
        let [mean, ..] = course.waves();
        if mean < 1.0e-3 {
            return 1.0;
        }
        (course.mean + course.swing * course.hour.cos()).max(0.0) / mean
    }
}

/// Of what cold air cannot hold any more, the share that stays in it as mist.
/// The rest is dew.
const STAYS: f64 = 0.3;
/// m/s of the lower air's wind that mixes most mist into the drier air above.
const MIXES: f64 = 10.0;
/// How much nearer to full the air in low, sheltered land is than in the mean
/// of the country, as a power of e: cold air and water gather there.
const GATHERS: f64 = 0.04;

/// The dampness near the ground at an hour that is `warmer` than the mean of its
/// day (K), and so much `in_gaps` of the clouds, and the mist in the low land,
/// kg/m³. In the mean it is so `damp` with what the air holds less by the share
/// `each_degree` with each degree less, of which `mists` kg/m³ hang in it where
/// there would be e times too much.
pub fn at_hour(
    [damp, each_degree, mists]: [f64; 3],
    [warmer, in_gaps]: [f64; 2],
    wind: f64,
) -> (f64, f64) {
    if damp <= 0.0 {
        return (0.0, 0.0);
    }
    let over = |warmer: f64| damp.ln() - each_degree * warmer;
    let calm = (-(wind / MIXES).powi(2)).exp();
    (
        over(warmer).exp().min(1.0),
        mists * (over(in_gaps) + GATHERS).max(0.0) * calm,
    )
}

impl Planet {
    /// kg/m³ of mist where the air at the ground has e times what it can hold of
    /// a substance: `full` kg/m³. What becomes dew and mist gives its `heat`
    /// (J/kg), so the night cools air that has much of it less.
    pub(crate) fn mists(&self, full: f64, each_degree: f64, heat: f64) -> f64 {
        let warms = heat * full * each_degree / (self.weight * self.heat);
        STAYS * full / (1.0 + warms)
    }
}

/// What the sun did to the air so far.
#[derive(Default)]
pub(crate) struct Swung {
    /// K that each cell's ground was off its mean in the last step. Empty before
    /// the first one with a sun.
    was: Vec<f64>,
    /// K of the same that the air over it has by now: what warm ground stirs
    /// gets deeper for hours.
    stirs: Vec<f64>,
    /// Where the sun is in the mean of the last day. Near the axis where it
    /// goes round.
    usual: V3,
}

impl Swung {
    /// How much of a day's hours there are in the weather's own time: 0 where
    /// the sun stands still in it, and 1 where it goes round.
    fn goes_round(&self, day: &Day) -> f64 {
        let across = |v: V3| length(sub(v, scale(day.axis, dot(day.axis, v))));
        (1.0 - across(self.usual) / across(day.sun).max(1.0e-6)).clamp(0.0, 1.0)
    }
}

impl Weather {
    /// K by which the ground of `cell` gets warmer by day and colder by night
    /// where the sun is overhead at noon, in the mean and in the gaps of its
    /// clouds: less where it is wet, and nothing at sea.
    pub fn swings(&self, cell: usize) -> [f64; 2] {
        let ground = &self.ground[cell];
        let dry = 1.0 - ground.wet;
        if dry <= 0.0 || self.climate.swings == 0.0 {
            return [0.0; 2];
        }
        let dries = 1.0 - DRIES * self.soil[cell].gives_now(ground);
        let clear = self.climate.swings * dry * dries;
        [clear * (1.0 - UNDER_CLOUD * self.cover(cell)), clear]
    }

    /// K that the air which the warm ground of `cell` stirs is warmer than in
    /// the mean of a day.
    pub(crate) fn stirs(&self, cell: usize) -> f64 {
        self.swung.stirs.get(cell).copied().unwrap_or(0.0)
    }

    /// `seconds` of day and night: what each cell's ground did to the air over
    /// it since the last step.
    pub(crate) fn swing(&mut self, seconds: f64) {
        let Some(day) = self.day else {
            self.swung = Swung::default();
            return;
        };
        let now: Vec<f64> = (0..self.grid.cells())
            .map(|cell| self.swings(cell)[0] * day.warmer(self.grid.up[cell]))
            .collect();
        let swung = &mut self.swung;
        if swung.was.len() != now.len() {
            // What it was like before is in the air already.
            swung.usual = day.sun;
            swung.stirs = now.iter().map(|now| now.max(0.0)).collect();
            swung.was = now;
            return;
        }
        let part = 1.0 - (-seconds * self.planet.turning.abs() / TAU).exp();
        for k in 0..3 {
            swung.usual[k] += part * (day.sun[k] - swung.usual[k]);
        }
        for ((air, now), was) in self.air.iter_mut().zip(&now).zip(&swung.was) {
            physics::rise(air, STIRRED * (now - was) / self.planet.warmer);
        }
        let part = 1.0 - (-seconds / (DEEPENS * 3600.0)).exp();
        for (stirs, now) in swung.stirs.iter_mut().zip(&now) {
            *stirs += part * (now.max(0.0) - *stirs);
        }
        swung.was = now;
    }

    /// What the hour is over each cell.
    pub(crate) fn hours(&self) -> Vec<Hour> {
        let Some(day) = self.day else {
            let mean = Hour {
                shines: 1.0,
                stirs: 0.0,
            };
            return vec![mean; self.grid.cells()];
        };
        let goes = self.swung.goes_round(&day);
        let hour = |((ground, up), stirs): ((&Ground, &V3), &f64)| Hour {
            // The sea keeps its warmth.
            shines: if ground.wet < 1.0 {
                1.0 + goes * (day.shines(*up) - 1.0)
            } else {
                1.0
            },
            stirs: *stirs,
        };
        let cells = self.ground.iter().zip(&self.grid.up);
        cells.zip(&self.swung.stirs).map(hour).collect()
    }
}
