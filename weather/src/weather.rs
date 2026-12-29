use crate::flow::{Room, rates};
use crate::grid::Grid;
use crate::math::{V3, dot, scale};
use crate::physics::{self, Climate, Ground, Now};
use crate::storms::{self, Dice, Storm};

/// The air over one cell: a lower, cooler layer with the water, and an upper,
/// warmer one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Air {
    /// How thick each is, lower first, m.
    pub thick: [f64; 2],
    /// The wind of each times how thick it is, m²/s.
    pub flow: [V3; 2],
    /// mm of water, as vapour and as cloud.
    pub vapour: f64,
    pub cloud: f64,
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
    /// m/s² for waves of the whole air. Less than the planet's own gravity:
    /// they only have to be faster than the wind, and a slower wave allows
    /// longer steps.
    pub gravity_of_all: f64,
    /// m/s² for waves between the two layers: gravity times how much warmer
    /// the upper air is, as a share.
    pub gravity_between: f64,
}

impl Planet {
    pub fn earth() -> Self {
        Self {
            radius: 6.371e6,
            turning: 7.292e-5,
            axis: [0.0, 1.0, 0.0],
            air: 10_000.0,
            gravity_of_all: 3.0,
            gravity_between: 1.5,
        }
    }

    /// m/s, of the fastest waves.
    pub(crate) fn wave_speed(&self) -> f64 {
        (self.gravity_of_all * self.air).sqrt()
    }

    /// Metres of air that the heat of one mm of condensing water lifts into
    /// the warmer layer.
    pub(crate) fn lifted_by_water(&self) -> f64 {
        const HEAT_OF_WATER: f64 = 2.5e6;
        const HEAT_OF_AIR: f64 = 1004.0;
        let warmer = self.gravity_between / 9.81 * 300.0;
        // 1 mm is 1 kg/m², and so is about 1 m of air.
        HEAT_OF_WATER / (HEAT_OF_AIR * warmer)
    }
}

/// The weather of a planet.
pub struct Weather {
    pub grid: Grid,
    pub planet: Planet,
    pub climate: Climate,
    pub(crate) ground: Vec<Ground>,
    pub air: Vec<Air>,
    /// Since it began.
    pub seconds: f64,
    /// Since it began: mm that rose and that rained, in each cell.
    pub risen: Vec<f64>,
    pub rained: Vec<f64>,
    /// In the last step: mm an hour of rain, and of vapour that became cloud,
    /// below 0 where clouds dissolved.
    pub(crate) now: Vec<Now>,
    pub storms: Vec<Storm>,
    pub dice: Dice,
    pub(crate) heights: Vec<f64>,
    /// Memory for a step, kept between steps.
    condensed: Vec<f64>,
    spread: Vec<f64>,
    room: Room,
    begun: Vec<Air>,
}

impl Weather {
    /// Still air as the climate has it over the `ground` in each direction from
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
        let begins = |(up, ground): (&V3, &Ground)| {
            let sine = dot(planet.axis, *up);
            let top = climate.top_at(sine) + 400.0 * (dice.roll() - 0.5);
            let low = top - ground.in_the_way();
            Air {
                thick: [low, planet.air - top],
                vapour: 0.7 * physics::holds(&climate, ground, top),
                ..Air::default()
            }
        };
        let air = grid.up.iter().zip(&ground).map(begins).collect();
        let cells = grid.cells();
        Self {
            planet,
            climate,
            air,
            seconds: 0.0,
            risen: vec![0.0; cells],
            rained: vec![0.0; cells],
            now: vec![Now::default(); cells],
            storms: Vec::new(),
            heights: ground.iter().map(Ground::in_the_way).collect(),
            ground,
            grid,
            dice,
            condensed: Vec::new(),
            spread: Vec::new(),
            room: Room::default(),
            begun: Vec::new(),
        }
    }

    /// The longest step it can take, s.
    pub fn longest_step(&self) -> f64 {
        // The waves with a strong wind behind them cross less than a cell.
        0.8 * self.grid.shortest / (self.planet.wave_speed() + 80.0)
    }

    /// `seconds` later. No longer than [`Self::longest_step`].
    pub fn step(&mut self, seconds: f64) {
        self.seconds += seconds;
        self.flow(seconds);
        storms::step(
            &self.grid,
            &self.planet,
            &self.climate,
            &mut self.storms,
            &mut self.dice,
            &mut self.air,
            seconds,
        );
        self.condensed.clear();
        for (cell, air) in self.air.iter_mut().enumerate() {
            let sine = dot(self.planet.axis, self.grid.up[cell]);
            let moved = physics::step(&self.climate, &self.ground[cell], sine, air, seconds);
            self.condensed.push(moved.condensed);
            self.risen[cell] += moved.risen;
            self.rained[cell] += moved.rained;
            let an_hour = 3600.0 / seconds;
            self.now[cell] = Now {
                rain: moved.rained * an_hour,
                grows: moved.condensed * an_hour,
            };
        }
        physics::warm(
            &self.grid,
            &self.planet,
            &mut self.condensed,
            &mut self.spread,
            &mut self.air,
        );
    }

    /// Only the winds and what they carry (three stages, third order in time).
    pub fn flow(&mut self, seconds: f64) {
        self.begun.clone_from(&self.air);
        for part in [0.0, 0.75, 1.0 / 3.0] {
            rates(
                &self.grid,
                &self.planet,
                &self.heights,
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
                air.vapour = mix(air.vapour, rate.vapour, begun.vapour);
                air.cloud = mix(air.cloud, rate.cloud, begun.cloud);
            }
        }
    }
}
