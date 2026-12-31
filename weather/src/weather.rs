use crate::day::{Day, Swung};
use crate::flow::{Room, rates};
use crate::grid::Grid;
use crate::math::{V3, dot, scale};
use crate::physics::{self, Amounts, Climate, Ground, Held, Hour, Moved, Now, SUBSTANCES};
use crate::soil::Soil;
use crate::stirred::{Pattern, Stirred};
use crate::storms::{self, Dice, Storm};

const DAY: f64 = 86_400.0;
/// Of a cell, how far waves with the wind behind them may go in one part of a
/// step.
const MOST_CROSSED: f64 = 0.9;

/// The air over one cell: a lower, cooler layer with the water, and an upper,
/// warmer one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Air {
    /// How thick each is, lower first, m.
    pub thick: [f64; 2],
    /// The wind of each times how thick it is, m²/s.
    pub flow: [V3; 2],
    /// kg/m² of each of the climate's substances, as vapour and as cloud.
    pub vapour: Amounts,
    pub cloud: Amounts,
}

impl Air {
    /// The wind of the lower (0) or upper (1) air, m/s, in the planet's axes.
    pub fn wind(&self, layer: usize) -> V3 {
        scale(self.flow[layer], 1.0 / self.thick[layer])
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Planet {
    /// m.
    pub radius: f64,
    /// Radians a second, and what it turns about.
    pub turning: f64,
    pub axis: V3,
    /// How thick both layers are together, m.
    pub air: f64,
    /// m/s².
    pub gravity: f64,
    /// kg/m³ of the lower air, and J that warm a kg of it by a degree.
    pub weight: f64,
    pub heat: f64,
    /// K near the ground where it is warmest, and how much warmer the upper air
    /// is than the lower, both brought to one height.
    pub warmest: f64,
    pub warmer: f64,
}

impl Planet {
    pub fn earth() -> Self {
        Self {
            radius: 6.371e6,
            turning: 7.292e-5,
            axis: [0.0, 1.0, 0.0],
            air: 10_000.0,
            gravity: 9.81,
            weight: 1.0,
            heat: 1004.0,
            warmest: 300.0,
            warmer: 46.0,
        }
    }

    /// m/s² for waves between the two layers.
    pub fn gravity_between(&self) -> f64 {
        self.gravity * self.warmer / self.warmest
    }

    /// K that air gets colder with each metre up: two thirds as much as dry air
    /// would.
    pub fn lapse(&self) -> f64 {
        0.66 * self.gravity / self.heat
    }

    /// How near to full the air at the ground is of what is full of it `up`
    /// metres higher, and holds less by the share `each_degree` with each degree
    /// that it gets colder.
    pub(crate) fn damp_under(&self, up: f64, each_degree: f64) -> f64 {
        // Air that rises gets colder as dry air does, and thinner, so it can take
        // a fifth more of that before it is full (Earth's dew point: 1.8 K of the
        // 9.8 K in a km).
        const THINNER: f64 = 0.82;
        (-each_degree * THINNER * self.gravity / self.heat * up.max(0.0)).exp()
    }

    /// K near `ground` under lower air that is `colder` than where it is warmest.
    pub(crate) fn warmth(&self, colder: f64, ground: &Ground) -> f64 {
        self.warmest - colder - self.lapse() * ground.height.max(0.0)
    }

    /// m/s² for waves of the whole air. Less than the planet's own gravity: they
    /// only have to be faster than the wind, and a slower wave allows longer
    /// steps. Were it no more than [`Self::gravity_between`], the two layers
    /// would be no fluid that can lie still.
    pub fn gravity_of_all(&self) -> f64 {
        2.0 * self.gravity_between()
    }

    /// m/s, of the fastest waves.
    pub(crate) fn wave_speed(&self) -> f64 {
        (self.gravity_of_all() * self.air).sqrt()
    }

    /// Metres of air that a J/m² lifts into the warmer layer.
    pub(crate) fn lifted(&self) -> f64 {
        1.0 / (self.heat * self.weight * self.warmer)
    }
}

/// The weather of a planet.
pub struct Weather {
    pub grid: Grid,
    pub planet: Planet,
    pub climate: Climate,
    pub(crate) ground: Vec<Ground>,
    pub(crate) soil: Vec<Soil>,
    pub air: Vec<Air>,
    /// Since it began.
    pub seconds: f64,
    /// Since it began: what rose and what fell in each cell.
    pub risen: Vec<Amounts>,
    pub fallen: Vec<Amounts>,
    /// In the last step: what fell, and the vapour that became cloud, below 0
    /// where clouds dissolved.
    pub(crate) now: Vec<Now>,
    /// Where the sun is now. None: every hour is the mean of its day.
    pub day: Option<Day>,
    pub(crate) swung: Swung,
    pub storms: Vec<Storm>,
    pub dice: Dice,
    pub(crate) heights: Vec<f64>,
    /// How high the climate pulls the lower air's top to over each cell, m.
    pub(crate) tops: Vec<f64>,
    held: Held,
    pub(crate) stirred: Stirred,
    /// Memory for a step, kept between steps.
    heat: Vec<f64>,
    spread: Vec<f64>,
    room: Room,
    begun: Vec<Air>,
}

/// How many of the largest patterns of the clouds that are finer than a cell
/// there are in the planet's radius: from one low to the next there are two.
pub(crate) fn waves(planet: &Planet, climate: &Climate) -> f32 {
    (2.0 * planet.radius / climate.storm_size) as f32
}

impl Weather {
    /// Air as the climate has it, as still as what lies below, over the `ground` in each direction from
    /// the planet's centre. A little uneven, as `seed` says: weather begins with
    /// what is not the same everywhere.
    pub fn new(
        side: usize,
        planet: Planet,
        climate: Climate,
        seed: u64,
        ground: impl Fn(V3) -> Ground,
    ) -> Self {
        let grid = Grid::new(side, planet.radius);
        let ground: Vec<Ground> = grid.up.iter().map(|up| ground(*up)).collect();
        let mut dice = Dice(seed);
        let (mut tops, mut held) = (Vec::new(), Held::default());
        held.follow(climate.below, &grid, &planet);
        climate.tops(&planet, &grid.up, &held, &mut tops);
        let begins = |((up, ground), top): ((&V3, &Ground), &f64)| {
            let top = top + 0.04 * planet.air * (dice.roll() - 0.5);
            let low = top - ground.in_the_way();
            let mut vapour = [0.0; SUBSTANCES];
            for (i, substance) in climate.carried() {
                vapour[i] = 0.7 * substance.most(ground, climate.colder_at(top));
            }
            // Both layers go along with what lies below.
            let thick = [low, planet.air - top];
            let below = climate.below.over(&planet, *up);
            Air {
                thick,
                flow: thick.map(|thick| scale(below, thick)),
                vapour,
                ..Air::default()
            }
        };
        let air = grid.up.iter().zip(&ground).zip(&tops).map(begins).collect();
        let cells = grid.cells();
        let mut weather = Self {
            soil: vec![Soil::default(); cells],
            stirred: Stirred::new(side, seed, waves(&planet, &climate)),
            planet,
            climate,
            air,
            seconds: 0.0,
            risen: vec![[0.0; SUBSTANCES]; cells],
            fallen: vec![[0.0; SUBSTANCES]; cells],
            now: vec![Now::default(); cells],
            day: None,
            swung: Swung::default(),
            storms: Vec::new(),
            tops,
            held,
            heights: ground.iter().map(Ground::in_the_way).collect(),
            ground,
            grid,
            dice,
            heat: Vec::new(),
            spread: Vec::new(),
            room: Room::default(),
            begun: Vec::new(),
        };
        for cell in 0..cells {
            weather.soil[cell] = weather.soil_before(cell);
        }
        weather
    }

    /// Brings what only shifts the balance of the weather, how warm the planet
    /// is, how much warmer its upper air and how deep its air, `seconds` of
    /// the way to that of `to`, at the pace that the air warms
    /// ([`Climate::warming_days`]). The winds, clouds and storms go on. What
    /// else differs in `to` is left: it makes another weather.
    pub fn drift_towards(&mut self, to: &Planet, seconds: f64) {
        let part = 1.0 - (-seconds / (self.climate.warming_days * DAY)).exp();
        let toward = |now: f64, to: f64| {
            let next = now + (to - now) * part;
            if (to - next).abs() <= 1.0e-6 * to.abs() {
                to
            } else {
                next
            }
        };
        self.planet.warmest = toward(self.planet.warmest, to.warmest);
        self.planet.warmer = toward(self.planet.warmer, to.warmer);
        let air = toward(self.planet.air, to.air);
        if air == self.planet.air {
            return;
        }
        self.planet.air = air;
        // The upper air takes what is more or less, as far as it can.
        let least = physics::THIN * air;
        for (cell, ground) in self.air.iter_mut().zip(&self.heights) {
            let low = cell.thick[0].min((air - ground - least).max(least));
            let high = (air - ground - low).max(least);
            for (layer, thick) in [low, high].into_iter().enumerate() {
                cell.flow[layer] = scale(cell.flow[layer], thick / cell.thick[layer]);
                cell.thick[layer] = thick;
            }
        }
    }

    /// The thinnest that a layer is on its own, m.
    pub(crate) fn least_air(&self) -> f64 {
        physics::THIN * self.planet.air
    }

    /// m/s, of a wind that is strong for this planet.
    fn strong(&self) -> f64 {
        80.0 + self.climate.below.equator.abs() + self.climate.below.belts.abs()
    }

    /// The longest step it can take, s.
    pub fn longest_step(&self) -> f64 {
        // The waves with a strong wind behind them cross less than a cell.
        let crossed = 0.8 * self.grid.shortest / (self.planet.wave_speed() + self.strong());
        // And the planet turns the wind by less than half a radian.
        crossed.min(0.25 / self.planet.turning.abs().max(1.0e-9))
    }

    /// In how many parts the winds go through a step: more than one only in
    /// storms that outrun it.
    fn parts(&self, seconds: f64) -> u32 {
        let speed = |air: &Air| {
            let square = |flow: V3| dot(flow, flow);
            let fastest = (0..2)
                .map(|l| square(air.flow[l]) / (air.thick[l] * air.thick[l]))
                .fold(0.0, f64::max);
            let waves = self.planet.gravity_of_all() * (air.thick[0] + air.thick[1]);
            fastest.sqrt() + waves.max(0.0).sqrt()
        };
        let fastest = self.air.iter().map(speed).fold(0.0, f64::max);
        let crossed = seconds * fastest / self.grid.shortest;
        ((crossed / MOST_CROSSED).ceil() as u32).clamp(1, 8)
    }

    /// What the `air` and the `soil` of `cell` do in `seconds` of an `hour`.
    fn over(
        &self,
        cell: usize,
        hour: Hour,
        (air, soil): (&mut Air, &mut Soil),
        seconds: f64,
    ) -> Moved {
        physics::step(
            &self.planet,
            &self.climate,
            &self.ground[cell],
            (self.grid.up[cell], self.tops[cell], self.held.belt(cell)),
            hour,
            (air, soil),
            seconds,
        )
    }

    /// Works out what rises and falls at this moment, for a weather that begins
    /// from another or from [bytes](Self::read): they have what is in the air, and
    /// a step finds what falls out of it. No time goes by.
    pub fn foresee(&mut self) {
        let seconds = self.longest_step();
        self.swing(0.0);
        for (cell, hour) in self.hours().into_iter().enumerate() {
            let (mut air, mut soil) = (self.air[cell], self.soil[cell]);
            let moved = self.over(cell, hour, (&mut air, &mut soil), seconds);
            self.now[cell] = Now::of(&moved, seconds);
        }
    }

    /// `seconds` later. No longer than [`Self::longest_step`].
    pub fn step(&mut self, seconds: f64) {
        self.seconds += seconds;
        self.held
            .follow(self.climate.below, &self.grid, &self.planet);
        let parts = self.parts(seconds);
        for _ in 0..parts {
            self.flow(seconds / f64::from(parts));
        }
        storms::step(
            &self.grid,
            &self.planet,
            &self.climate,
            &mut self.storms,
            &mut self.dice,
            &mut self.air,
            seconds,
        );
        self.climate
            .tops(&self.planet, &self.grid.up, &self.held, &mut self.tops);
        self.swing(seconds);
        let hours = self.hours();
        self.heat.clear();
        let fastest = self.strong() + self.planet.wave_speed();
        for (cell, hour) in hours.into_iter().enumerate() {
            let (mut air, mut soil) = (self.air[cell], self.soil[cell]);
            physics::mend(&mut air, fastest);
            let moved = self.over(cell, hour, (&mut air, &mut soil), seconds);
            (self.air[cell], self.soil[cell]) = (air, soil);
            self.heat.push(moved.heat);
            for i in 0..SUBSTANCES {
                self.risen[cell][i] += moved.risen[i];
                self.fallen[cell][i] += moved.fallen[i];
            }
            self.now[cell] = Now::of(&moved, seconds);
        }
        physics::warm(
            &self.grid,
            &self.planet,
            &mut self.heat,
            &mut self.spread,
            &mut self.air,
        );
        let (radius, days) = (self.planet.radius, self.climate.storm_days);
        let waves = waves(&self.planet, &self.climate);
        // Clouds are in the lower air.
        self.stirred.step(radius, (days, waves), seconds, |cell| {
            self.air[cell].wind(0)
        });
    }

    /// How the wind has stirred the patterns of the clouds that are finer than a
    /// cell.
    pub fn patterns(&self) -> &[Pattern; 2] {
        &self.stirred.patterns
    }

    /// Only the winds and what they carry (three stages, third order in time).
    pub fn flow(&mut self, seconds: f64) {
        self.begun.clone_from(&self.air);
        for part in [0.0, 0.75, 1.0 / 3.0] {
            rates(
                &self.grid,
                &self.planet,
                &self.heights,
                &self.held.sides,
                &self.air,
                &mut self.room,
            );
            for ((air, rate), begun) in self.air.iter_mut().zip(&self.room.rate).zip(&self.begun) {
                let mix = |now: f64, rate: f64, begun: f64| {
                    part * begun + (1.0 - part) * (now + seconds * rate)
                };
                for l in 0..2 {
                    air.thick[l] = mix(air.thick[l], rate.thick[l], begun.thick[l]);
                    for k in 0..3 {
                        air.flow[l][k] = mix(air.flow[l][k], rate.flow[l][k], begun.flow[l][k]);
                    }
                }
                for i in 0..SUBSTANCES {
                    air.vapour[i] = mix(air.vapour[i], rate.vapour[i], begun.vapour[i]);
                    air.cloud[i] = mix(air.cloud[i], rate.cloud[i], begun.cloud[i]);
                }
            }
        }
    }
}
