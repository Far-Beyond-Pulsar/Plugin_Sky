use crate::flow::{Room, rates};
use crate::grid::Grid;
use crate::math::{V3, scale};
use crate::physics::{self, Climate, Exchange};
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
    pub ground: Vec<Exchange>,
    pub air: Vec<Air>,
    /// Since it began: mm that rose and that rained, in each cell.
    pub risen: Vec<f64>,
    pub rained: Vec<f64>,
    pub storms: Vec<Storm>,
    pub dice: Dice,
    heights: Vec<f64>,
    room: Room,
    begun: Vec<Air>,
}

impl Weather {
    /// Still air as the climate has it, over an open sea. A little uneven, as
    /// `seed` says: weather begins with what is not the same everywhere.
    pub fn new(side: usize, planet: Planet, climate: Climate, seed: u32) -> Self {
        let grid = Grid::new(side, planet.radius);
        let ground = vec![
            Exchange {
                height: 0.0,
                wet: 1.0
            };
            grid.cells()
        ];
        let mut state = seed;
        let mut random = || {
            state = state.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
            f64::from((state >> 9) ^ (state >> 20)) / f64::from(u32::MAX >> 9) - 0.5
        };
        let air = (0..grid.cells())
            .map(|cell| {
                let sine = crate::math::dot(planet.axis, grid.up[cell]);
                let low = climate.low_at_equator
                    + (climate.low_at_poles - climate.low_at_equator) * sine * sine
                    + 400.0 * random();
                Air {
                    thick: [low, planet.air - low],
                    vapour: 0.7 * physics::holds(&climate, low),
                    ..Air::default()
                }
            })
            .collect::<Vec<_>>();
        let cells = grid.cells();
        Self {
            grid,
            planet,
            climate,
            ground,
            air,
            risen: vec![0.0; cells],
            rained: vec![0.0; cells],
            storms: Vec::new(),
            dice: Dice(u64::from(seed)),
            heights: Vec::new(),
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
        for (cell, air) in self.air.iter_mut().enumerate() {
            let up = self.grid.up[cell];
            let moved = physics::step(
                &self.climate,
                &self.planet,
                &self.ground[cell],
                up,
                air,
                seconds,
            );
            self.risen[cell] += moved.risen;
            self.rained[cell] += moved.rained;
        }
    }

    /// Only the winds and what they carry (three stages, third order in time).
    pub fn flow(&mut self, seconds: f64) {
        self.heights.clear();
        self.heights
            .extend(self.ground.iter().map(|ground| ground.height));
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

    /// How much of the sky over `cell` clouds hide, 0 to 1.
    pub fn cover(&self, cell: usize) -> f64 {
        let air = &self.air[cell];
        let full = air.vapour / physics::holds(&self.climate, air.thick[0]);
        physics::hidden(&self.climate, full).max(1.0 - (-air.cloud / 0.1).exp())
    }
}
