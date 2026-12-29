//! The state of the weather as bytes, to save it and to send it, and as the
//! start of another one with cells of another size.

use crate::math::{V3, add, cross, dot, level, scale, sub, unit};
use crate::physics::{Climate, Ground};
use crate::storms::{Dice, Storm};
use crate::weather::{Air, Planet, Weather};

/// The first byte: a later layout has another.
const LAYOUT: u8 = 1;
/// The most cells along a side that are read.
const FINEST: usize = 256;
/// Numbers of a cell's air ([`numbers`]).
const EACH: usize = 8;

/// Two level directions at `up`.
fn level_pair(up: V3) -> [V3; 2] {
    let other = if up[0].abs() < 0.7 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let x = unit(level(other, up));
    [x, cross(up, x)]
}

/// A cell's air: its wind is level, so two numbers have it.
fn numbers(air: &Air, up: V3) -> [f64; EACH] {
    let [x, y] = level_pair(up);
    let [low, high] = air.flow;
    [
        air.thick[0],
        air.thick[1],
        dot(low, x),
        dot(low, y),
        dot(high, x),
        dot(high, y),
        air.vapour,
        air.cloud,
    ]
}

fn air_of(n: [f64; EACH], up: V3) -> Air {
    let [x, y] = level_pair(up);
    let flow = |a: f64, b: f64| add(scale(x, a), scale(y, b));
    Air {
        thick: [n[0], n[1]],
        flow: [flow(n[2], n[3]), flow(n[4], n[5])],
        vapour: n[6].max(0.0),
        cloud: n[7].max(0.0),
    }
}

struct Bytes<'a>(&'a [u8]);

impl Bytes<'_> {
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (head, rest) = self.0.split_first_chunk()?;
        self.0 = rest;
        Some(*head)
    }

    fn number(&mut self) -> Option<f64> {
        let number = f64::from(f32::from_le_bytes(self.take()?));
        number.is_finite().then_some(number)
    }
}

impl Weather {
    /// All that goes on: 16 bytes a cell and a little more. What it reads back
    /// as is off by less than a 65 000th of the range of each value.
    pub fn write(&self) -> Vec<u8> {
        let mut out = vec![LAYOUT];
        out.extend((self.grid.side() as u16).to_le_bytes());
        out.extend(self.seconds.to_le_bytes());
        out.extend(self.dice.0.to_le_bytes());
        out.extend((self.storms.len() as u16).to_le_bytes());
        for storm in &self.storms {
            let [x, y, z] = storm.at;
            for number in [x, y, z, storm.age, storm.life, storm.radius, storm.push] {
                out.extend((number as f32).to_le_bytes());
            }
        }
        let cells: Vec<_> = self.air.iter().zip(&self.grid.up).collect();
        for k in 0..EACH {
            let value = |(air, up): &(&Air, &V3)| numbers(air, **up)[k];
            let values: Vec<f64> = cells.iter().map(value).collect();
            let least = values.iter().copied().fold(f64::MAX, f64::min) as f32;
            let most = values.iter().copied().fold(f64::MIN, f64::max) as f32;
            out.extend(least.to_le_bytes());
            out.extend(most.to_le_bytes());
            let range = f64::from(most - least).max(1.0e-30);
            for value in values {
                let share = (value - f64::from(least)) / range;
                out.extend(((share * 65_535.0).round() as u16).to_le_bytes());
            }
        }
        out
    }

    /// What was [written](Self::write), going on in this climate over this
    /// ground. None where `bytes` are no weather.
    pub fn read(
        bytes: &[u8],
        planet: Planet,
        climate: Climate,
        ground: impl Fn(V3) -> Ground,
    ) -> Option<Self> {
        let mut bytes = Bytes(bytes);
        let [layout] = bytes.take()?;
        let side = usize::from(u16::from_le_bytes(bytes.take()?));
        if layout != LAYOUT || !(2..=FINEST).contains(&side) {
            return None;
        }
        let seconds = f64::from_le_bytes(bytes.take()?);
        let dice = Dice(u64::from_le_bytes(bytes.take()?));
        let mut storms = Vec::new();
        for _ in 0..u16::from_le_bytes(bytes.take()?) {
            let mut number = || bytes.number();
            storms.push(Storm {
                at: [number()?, number()?, number()?],
                age: number()?,
                life: number()?.max(1.0),
                radius: number()?.max(1.0),
                push: number()?,
            });
        }
        let count = 6 * side * side;
        if bytes.0.len() != EACH * (8 + 2 * count) || !seconds.is_finite() {
            return None;
        }
        let mut cells = vec![[0.0; EACH]; count];
        for k in 0..EACH {
            let (least, most) = (bytes.number()?, bytes.number()?);
            for cell in &mut cells {
                let share = f64::from(u16::from_le_bytes(bytes.take()?)) / 65_535.0;
                cell[k] = least + share * (most - least);
            }
        }
        if cells.iter().any(|cell| cell[0] <= 0.0 || cell[1] <= 0.0) {
            return None;
        }
        let mut weather = Self::new(side, planet, climate, dice.0, ground);
        for ((air, up), cell) in weather.air.iter_mut().zip(&weather.grid.up).zip(cells) {
            *air = air_of(cell, *up);
        }
        (weather.seconds, weather.dice, weather.storms) = (seconds, dice, storms);
        Some(weather)
    }

    /// Goes on from the weather of the same planet in cells of another size.
    pub fn go_on_from(&mut self, other: &Self) {
        let planet = &self.planet;
        for (cell, air) in self.air.iter_mut().enumerate() {
            let up = self.grid.up[cell];
            let near = other.grid.at(up);
            let away = scale(sub(up, other.grid.up[near]), planet.radius);
            let parts = other.grid.slopes[near].map(|slope| dot(slope.map(f64::from), away));
            // A value there, from the cell's own and how it changes round it.
            let value = |of: &dyn Fn(usize) -> f64| {
                let own = of(near);
                let (mut sum, mut least, mut most) = (own, own, own);
                for (part, next) in parts.iter().zip(other.grid.neighbours[near]) {
                    let next = of(next as usize);
                    sum += part * (next - own);
                    (least, most) = (least.min(next), most.max(next));
                }
                sum.clamp(least, most)
            };
            let vector = |of: &dyn Fn(usize) -> V3| [0, 1, 2].map(|k| value(&|cell| of(cell)[k]));
            // The land may stand higher in one of them than in the other: it is
            // the top of the air that is the same.
            let ground = self.heights[cell];
            let top = value(&|cell| other.air[cell].thick[0] + other.heights[cell]);
            let low = (top - ground).max(1.0);
            let high = (planet.air - ground - low).max(1.0);
            let wind = |layer| level(vector(&|cell| other.air[cell].wind(layer)), up);
            *air = Air {
                thick: [low, high],
                flow: [scale(wind(0), low), scale(wind(1), high)],
                vapour: value(&|cell| other.air[cell].vapour),
                cloud: value(&|cell| other.air[cell].cloud),
            };
        }
        (self.seconds, self.dice) = (other.seconds, other.dice);
        self.storms.clone_from(&other.storms);
    }
}
