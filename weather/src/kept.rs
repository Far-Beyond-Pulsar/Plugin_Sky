//! The state of the weather as bytes, to save it and to send it, and as the
//! start of another one with cells of another size.

use crate::math::{V3, add, cross, dot, level, scale, sub, unit};
use crate::physics::{Climate, Ground, SUBSTANCES};
use crate::soil::Soil;
use crate::storms::{Dice, Storm};
use crate::weather::{Air, Planet, Weather};

/// The first byte: a later layout has another.
const LAYOUT: u8 = 6;
/// The layout before the patterns told their waves: still read.
const WITHOUT_WAVES: u8 = 5;
/// The layout before the planet's drifting values were kept: still read.
const UNDRIFTED: u8 = 4;
/// The most cells along a side that are read.
const FINEST: usize = 256;
/// Numbers of a cell's air ([`numbers`]): those of its winds, and with all
/// substances.
const WINDS: usize = 6;
const AIR: usize = WINDS + 2 * SUBSTANCES;
/// And those of its soil: for each substance, what is in its top, below and on
/// it.
const MOST: usize = AIR + 3 * SUBSTANCES;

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
fn numbers(air: &Air, up: V3) -> [f64; AIR] {
    let [x, y] = level_pair(up);
    let [low, high] = air.flow;
    let mut numbers = [0.0; AIR];
    numbers[..WINDS].copy_from_slice(&[
        air.thick[0],
        air.thick[1],
        dot(low, x),
        dot(low, y),
        dot(high, x),
        dot(high, y),
    ]);
    for i in 0..SUBSTANCES {
        numbers[WINDS + 2 * i] = air.vapour[i];
        numbers[WINDS + 2 * i + 1] = air.cloud[i];
    }
    numbers
}

fn air_of(n: &[f64; MOST], up: V3) -> Air {
    let [x, y] = level_pair(up);
    let flow = |a: f64, b: f64| add(scale(x, a), scale(y, b));
    Air {
        thick: [n[0], n[1]],
        flow: [flow(n[2], n[3]), flow(n[4], n[5])],
        vapour: std::array::from_fn(|i| n[WINDS + 2 * i].max(0.0)),
        cloud: std::array::from_fn(|i| n[WINDS + 2 * i + 1].max(0.0)),
    }
}

fn soil_of(n: &[f64; MOST]) -> Soil {
    let store = |k: usize| std::array::from_fn(|i| n[AIR + 3 * i + k].max(0.0));
    Soil {
        top: store(0),
        deep: store(1),
        snow: store(2),
    }
}

/// A direction in two numbers of -1 to 1 (the octahedron's faces, laid flat).
pub fn flat(towards: [f32; 3]) -> [f32; 2] {
    let [x, y, z] = towards;
    let all = (x.abs() + y.abs() + z.abs()).max(1.0e-12);
    let (x, y) = (x / all, y / all);
    if z >= 0.0 {
        [x, y]
    } else {
        [(1.0 - y.abs()).copysign(x), (1.0 - x.abs()).copysign(y)]
    }
}

/// The direction that is [`flat`] there.
pub fn round([x, y]: [f32; 2]) -> [f32; 3] {
    let z = 1.0 - x.abs() - y.abs();
    let under = (-z).max(0.0);
    let (x, y) = (x - under.copysign(x), y - under.copysign(y));
    let long = (x * x + y * y + z * z).sqrt().max(1.0e-12);
    [x / long, y / long, z / long]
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
    /// How many numbers a cell has with this climate's substances.
    fn each(climate: &Climate) -> usize {
        WINDS + 2 * climate.carried().count()
    }

    /// Those of its soil. None where nothing soaks into any ground.
    fn each_of_soil(&self) -> usize {
        if self.ground.iter().all(|ground| ground.soaks == 0.0) {
            return 0;
        }
        3 * self.climate.carried().count()
    }

    /// All that goes on: 20 bytes a cell, 4 more for each substance, 6 more for
    /// each where the planet has soil, and a little more. What it reads back as is off by less than a 65 000th of the
    /// range of each value.
    pub fn write(&self) -> Vec<u8> {
        let (each, of_soil) = (Self::each(&self.climate), self.each_of_soil());
        let mut out = vec![LAYOUT, (each + of_soil) as u8];
        out.extend((self.grid.side() as u16).to_le_bytes());
        out.extend(self.seconds.to_le_bytes());
        out.extend(self.dice.0.to_le_bytes());
        for value in [self.planet.warmest, self.planet.warmer, self.planet.air] {
            out.extend(value.to_le_bytes());
        }
        out.extend((self.storms.len() as u16).to_le_bytes());
        for storm in &self.storms {
            let [x, y, z] = storm.at;
            for number in [x, y, z, storm.age, storm.life, storm.radius, storm.push] {
                out.extend((number as f32).to_le_bytes());
            }
        }
        let cells: Vec<_> = self.air.iter().zip(&self.grid.up).collect();
        let of_air = |k: usize| -> Vec<f64> {
            let value = |(air, up): &(&Air, &V3)| numbers(air, **up)[k];
            cells.iter().map(value).collect()
        };
        let of_soil = (0..of_soil).map(|k| {
            let value = |soil: &Soil| [soil.top, soil.deep, soil.snow][k % 3][k / 3];
            self.soil.iter().map(value).collect::<Vec<f64>>()
        });
        for values in (0..each).map(of_air).chain(of_soil) {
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
        for pattern in &self.stirred.patterns {
            out.extend(pattern.made.to_le_bytes());
            out.extend(pattern.age.to_le_bytes());
            out.extend(pattern.waves.to_le_bytes());
            for number in pattern.from.iter().flat_map(|from| flat(*from)) {
                out.extend(((number * 32_767.0).round() as i16).to_le_bytes());
            }
        }
        out
    }

    /// What was [written](Self::write), going on in this climate over this
    /// ground. None where `bytes` are no weather.
    pub fn read(
        bytes: &[u8],
        mut planet: Planet,
        climate: Climate,
        ground: impl Fn(V3) -> Ground,
    ) -> Option<Self> {
        let mut bytes = Bytes(bytes);
        let [layout, each] = bytes.take()?;
        let each = usize::from(each);
        let side = usize::from(u16::from_le_bytes(bytes.take()?));
        let of_air = Self::each(&climate);
        let of_soil = [0, 3 * climate.carried().count()];
        let fits = of_soil.iter().any(|soil| each == of_air + soil);
        if !(UNDRIFTED..=LAYOUT).contains(&layout) || !fits || !(2..=FINEST).contains(&side) {
            return None;
        }
        let seconds = f64::from_le_bytes(bytes.take()?);
        let dice = Dice(u64::from_le_bytes(bytes.take()?));
        let told_waves = layout > WITHOUT_WAVES;
        if layout > UNDRIFTED {
            // Where it had got to. It goes on towards what is asked for.
            for value in [&mut planet.warmest, &mut planet.warmer, &mut planet.air] {
                *value = f64::from_le_bytes(bytes.take()?);
                if !(value.is_finite() && *value > 0.0) {
                    return None;
                }
            }
        }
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
        let patterns = 2 * (8 + 4 * usize::from(told_waves) + 4 * count);
        if bytes.0.len() != each * (8 + 2 * count) + patterns || !seconds.is_finite() {
            return None;
        }
        let mut cells = vec![[0.0; MOST]; count];
        for k in 0..each {
            let (least, most) = (bytes.number()?, bytes.number()?);
            // The soil's come after those of all substances that air can have.
            let at = if k < of_air { k } else { AIR + k - of_air };
            for cell in &mut cells {
                let share = f64::from(u16::from_le_bytes(bytes.take()?)) / 65_535.0;
                cell[at] = least + share * (most - least);
            }
        }
        if cells.iter().any(|cell| cell[0] <= 0.0 || cell[1] <= 0.0) {
            return None;
        }
        let mut weather = Self::new(side, planet, climate, dice.0, ground);
        for ((air, up), cell) in weather.air.iter_mut().zip(&weather.grid.up).zip(&cells) {
            *air = air_of(cell, *up);
        }
        if each > of_air {
            for (soil, cell) in weather.soil.iter_mut().zip(&cells) {
                *soil = soil_of(cell);
            }
        }
        for pattern in &mut weather.stirred.patterns {
            pattern.made = u32::from_le_bytes(bytes.take()?);
            pattern.age = (bytes.number()? as f32).clamp(0.0, 1.0);
            if told_waves {
                pattern.waves = (bytes.number()? as f32).max(0.0);
            }
            for from in &mut pattern.from {
                let mut number = || Some(f32::from(i16::from_le_bytes(bytes.take()?)) / 32_767.0);
                *from = round([number()?, number()?]);
            }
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
                vapour: std::array::from_fn(|i| value(&|cell| other.air[cell].vapour[i])),
                cloud: std::array::from_fn(|i| value(&|cell| other.air[cell].cloud[i])),
            };
        }
        self.soil_from(other);
        (self.seconds, self.dice) = (other.seconds, other.dice);
        self.storms.clone_from(&other.storms);
        self.stirred.go_on_from(&other.stirred);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_direction_laid_flat_is_the_same_again() {
        let grid = crate::Grid::new(6, 1.0);
        let axes = [0, 1, 2].map(|k| std::array::from_fn(|i| f64::from(u8::from(i == k))));
        let below = axes.map(|axis: V3| scale(axis, -1.0));
        for up in grid.up.iter().chain(&axes).chain(&below) {
            let towards = up.map(|v| v as f32);
            let laid = flat(towards);
            assert!(laid.iter().all(|v| v.abs() <= 1.0), "{laid:?}");
            let again = round(laid);
            let off = again.iter().zip(towards).map(|(a, b)| (a - b).abs());
            assert!(off.fold(0.0, f32::max) < 1.0e-6, "{towards:?} {again:?}");
        }
    }

    /// Saves of the layouts before go on as they were.
    #[test]
    fn older_layouts_are_read() {
        let ground = |_: V3| Ground::SEA;
        let mut weather = Weather::new(6, Planet::earth(), Climate::default(), 3, ground);
        weather.step(weather.longest_step());
        let bytes = weather.write();
        // Each of the two patterns has its waves after its number and its age.
        let pattern = 12 + 4 * weather.grid.cells();
        let first = bytes.len() - 2 * pattern;
        let mut without_waves = bytes.clone();
        for at in [first + pattern, first] {
            without_waves.drain(at + 8..at + 12);
        }
        without_waves[0] = WITHOUT_WAVES;
        // The drifting values come after the clock and the dice.
        let mut undrifted = without_waves.clone();
        undrifted.drain(20..44);
        undrifted[0] = UNDRIFTED;
        let read = |bytes: &[u8]| Weather::read(bytes, Planet::earth(), Climate::default(), ground);
        for old in [without_waves, undrifted] {
            let again = read(&old).expect("it is weather");
            assert!(again.write() == bytes, "layout {}", old[0]);
        }
        let mut later = bytes.clone();
        later[0] = LAYOUT + 1;
        assert!(read(&later).is_none());
    }
}
