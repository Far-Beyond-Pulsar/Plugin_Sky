//! How the wind has stirred the air that the clouds are in.
//!
//! Clouds have patterns that are finer than a cell. A pattern drawn on the air
//! goes with it: a storm winds it into a spiral, and where the wind changes from
//! one place to the next it is drawn out to streaks. So each cell knows where its
//! air was when the pattern was drawn, and whoever draws the clouds reads the
//! pattern there.
//!
//! In time the wind would stir it to nothing. So there are two, each drawn anew
//! once it is old, when only the other one shows.

use crate::faces::{Faces, between};
use crate::math::{V3, scale, sub, unit};
use crate::storms::Dice;

/// Days that a pattern lasts, at least and at most.
const LASTS: [f64; 2] = [1.0, 15.0];
const DAY: f64 = 86_400.0;

/// A pattern on the air.
#[derive(Clone, Debug, PartialEq)]
pub struct Pattern {
    /// Which one it is: no two of a planet's have the same, and those of planets
    /// with other seeds have others.
    pub made: u32,
    /// Of the time that it lasts, how much is over: 0 to 1.
    pub age: f32,
    /// How many of its longest waves there are in the planet's radius: as the
    /// climate had it when the pattern was made. One that is to be seen keeps
    /// them when the climate changes, as others would be another pattern.
    pub waves: f32,
    /// Where the air of each cell was when it was made: a direction from the
    /// planet's centre.
    pub from: Vec<[f32; 3]>,
}

impl Pattern {
    fn new(made: u32, age: f32, waves: f32, middles: &[V3]) -> Self {
        let from = middles.iter().map(|up| up.map(|v| v as f32)).collect();
        Self {
            made,
            age,
            waves,
            from,
        }
    }

    /// How much of it there is to see: none when it begins and when it ends.
    pub fn shows(&self) -> f32 {
        1.0 - (2.0 * self.age - 1.0).abs()
    }
}

/// The patterns, and memory for a step.
pub(crate) struct Stirred {
    pub patterns: [Pattern; 2],
    faces: Faces,
    middles: Vec<V3>,
    begun: Vec<[f32; 6]>,
}

impl Stirred {
    /// For faces of `side` x `side` cells, with patterns of so many `waves`.
    pub fn new(side: usize, seed: u64, waves: f32) -> Self {
        let faces = Faces::new(side);
        let middles: Vec<V3> = faces.middles().collect();
        // One has the even numbers from here, and the other the odd ones.
        let first = (Dice(seed).roll() * f64::from(u32::MAX)) as u32;
        let new = |made, age| Pattern::new(made, age, waves, &middles);
        Self {
            patterns: [new(first, 0.0), new(first.wrapping_add(1), 0.5)],
            faces,
            middles,
            begun: Vec::new(),
        }
    }

    /// `seconds` later in the `wind` of each cell (m/s), on a planet where
    /// storms last some `days`, and a new pattern has so many `waves`.
    pub fn step(
        &mut self,
        radius: f64,
        (days, waves): (f64, f32),
        seconds: f64,
        wind: impl Fn(usize) -> V3,
    ) {
        let lasts = days.clamp(LASTS[0], LASTS[1]) * DAY;
        for pattern in &mut self.patterns {
            pattern.age += (seconds / lasts) as f32;
            if pattern.age >= 1.0 {
                let over = pattern.age.fract();
                *pattern = Pattern::new(pattern.made.wrapping_add(2), over, waves, &self.middles);
            }
        }
        // The air comes from upwind, and what it was made of there with it.
        self.bordered();
        for cell in 0..self.middles.len() {
            let upwind = scale(wind(cell), seconds / radius);
            self.set(cell, unit(sub(self.middles[cell], upwind)));
        }
    }

    /// The same patterns in cells of another size.
    pub fn go_on_from(&mut self, other: &Self) {
        self.begun.clear();
        let faces = other.faces.with_borders(|cell| other.both(cell));
        self.begun.extend(faces);
        for (own, other) in self.patterns.iter_mut().zip(&other.patterns) {
            (own.made, own.age, own.waves) = (other.made, other.age, other.waves);
        }
        let side = other.faces.side();
        for cell in 0..self.middles.len() {
            let both = between(side, self.middles[cell], |cell| self.begun[cell]);
            self.put(cell, both);
        }
    }

    fn both(&self, cell: usize) -> [f32; 6] {
        let [a, b] = [0, 1].map(|k| self.patterns[k].from[cell]);
        [a[0], a[1], a[2], b[0], b[1], b[2]]
    }

    fn bordered(&mut self) {
        let mut begun = std::mem::take(&mut self.begun);
        begun.clear();
        begun.extend(self.faces.with_borders(|cell| self.both(cell)));
        self.begun = begun;
    }

    fn set(&mut self, cell: usize, upwind: V3) {
        let both = between(self.faces.side(), upwind, |cell| self.begun[cell]);
        self.put(cell, both);
    }

    fn put(&mut self, cell: usize, [a, b, c, d, e, f]: [f32; 6]) {
        for (pattern, [x, y, z]) in self.patterns.iter_mut().zip([[a, b, c], [d, e, f]]) {
            let long = (x * x + y * y + z * z).sqrt();
            // Air from opposite sides of the planet meets: it stays as it was.
            if long > 1.0e-3 {
                pattern.from[cell] = [x / long, y / long, z / long];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::cross;

    /// Air that goes round the planet like a wheel brings its pattern along, over
    /// all edges of the faces and without wearing it down.
    #[test]
    fn a_pattern_goes_with_the_air() {
        let mut stirred = Stirred::new(24, 1, 1.0);
        // Half round in steps of a 25th of a cell, about no axis of the cube.
        let axis = unit([0.3, 1.0, -0.4]);
        let turns = std::f64::consts::PI / 1200.0;
        let ups = stirred.middles.clone();
        for _ in 0..1200 {
            stirred.step(1.0, (1.0, 1.0), 1.0, |cell| {
                scale(cross(axis, ups[cell]), turns)
            });
        }
        let [pattern, _] = &stirred.patterns;
        let mut worst: f64 = 0.0;
        for (up, from) in stirred.middles.iter().zip(&pattern.from) {
            // Half round is over the axis and as far again.
            let along = 2.0 * crate::math::dot(*up, axis);
            let was = sub(scale(axis, along), *up);
            let off = sub(was, from.map(f64::from));
            worst = worst.max(crate::math::length(off));
        }
        // A cell is 0.065 wide.
        assert!(worst < 0.01, "{worst}");
    }

    #[test]
    fn a_new_pattern_comes_while_the_other_one_shows() {
        let mut stirred = Stirred::new(4, 1, 1.0);
        let mut made = stirred
            .patterns
            .each_ref()
            .map(|pattern| pattern.made)
            .to_vec();
        for _ in 0..1000 {
            let before = stirred.patterns.clone();
            stirred.step(1.0, (1.0, 2.0), 600.0, |_| [0.0; 3]);
            let [a, b] = &stirred.patterns;
            assert!((a.shows() + b.shows() - 1.0).abs() < 0.01);
            for (was, is) in before.iter().zip(&stirred.patterns) {
                if was.made != is.made {
                    // It does not jump: neither of them is to be seen.
                    assert!(was.shows() < 0.02 && is.shows() < 0.02);
                    assert!(!made.contains(&is.made));
                    made.push(is.made);
                    assert_eq!(is.waves, 2.0, "as the climate has them now");
                } else {
                    assert_eq!(is.waves, was.waves, "one that shows keeps its own");
                }
            }
        }
        assert!(made.len() > 10, "{made:?}");
    }
}
