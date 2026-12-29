//! Seas, coasts and mountains: the ground of a planet, in cells.

use crate::grid::{cell_at, direction};
use crate::math::{V3, scale};
use crate::physics::Ground;
use crate::weather::{Air, Weather};

/// The ground of a planet in `side` x `side` cells on each face.
#[derive(Clone, Debug, PartialEq)]
pub struct Land {
    side: usize,
    ground: Vec<Ground>,
}

impl Land {
    /// The mean of the ground at many places, about as many in each cell. None
    /// where a cell has none of them.
    pub fn of(side: usize, places: impl IntoIterator<Item = (V3, Ground)>) -> Option<Self> {
        let nothing = Ground {
            height: 0.0,
            wet: 0.0,
            loose: 0.0,
            soaks: 0.0,
            moist: 0.0,
        };
        let mut sums = vec![(nothing, 0.0); 6 * side * side];
        for (up, ground) in places {
            let (sum, count) = &mut sums[cell_at(side, up)];
            sum.height += ground.height;
            sum.wet += ground.wet;
            sum.loose += ground.loose;
            // Of what is no sea.
            sum.soaks += ground.soaks * (1.0 - ground.wet);
            sum.moist += ground.moist * ground.soaks * (1.0 - ground.wet);
            *count += 1.0;
        }
        let mean = |(sum, count): (Ground, f64)| {
            (count > 0.0).then(|| Ground {
                height: sum.height / count,
                wet: sum.wet / count,
                loose: sum.loose / count,
                soaks: sum.soaks / (count - sum.wet).max(1.0e-12),
                moist: sum.moist / sum.soaks.max(1.0e-12),
            })
        };
        let ground = sums.into_iter().map(mean).collect::<Option<_>>()?;
        Some(Self { side, ground })
    }

    /// The same in fewer cells.
    pub fn in_cells(&self, side: usize) -> Option<Self> {
        let middle = |k: usize| 2.0 * (k as f64 + 0.5) / self.side as f64 - 1.0;
        let up = |cell: usize| {
            let (row, x) = (cell / self.side, cell % self.side);
            direction(row / self.side, middle(x), middle(row % self.side))
        };
        let own = self.ground.iter().enumerate();
        Self::of(side, own.map(|(cell, ground)| (up(cell), *ground)))
    }

    /// The ground towards `up` from the planet's centre.
    pub fn at(&self, up: V3) -> Ground {
        self.ground[cell_at(self.side, up)]
    }
}

impl Weather {
    /// The planet has this ground from now on. What is over it goes on: the
    /// lower air ends as high as it did, and blows as fast.
    pub fn lay(&mut self, ground: impl Fn(V3) -> Ground) {
        let least = self.least_air();
        for (cell, up) in self.grid.up.iter().enumerate() {
            let new = ground(*up);
            let (was, is) = (self.heights[cell], new.in_the_way());
            let soil = self.soil[cell].moved(&self.ground[cell], &new);
            (self.ground[cell], self.heights[cell]) = (new, is);
            self.soil[cell] = soil.unwrap_or_else(|| self.soil_before(cell));
            if was == is {
                continue;
            }
            let Air { thick, flow, .. } = &mut self.air[cell];
            let low = (thick[0] + was - is).max(least);
            flow[0] = scale(flow[0], low / thick[0]);
            thick[0] = low;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Climate, Planet};

    /// Land in the east, 1 km high.
    fn half(up: V3) -> Ground {
        if up[0] < 0.0 {
            return Ground::SEA;
        }
        Ground {
            height: 1000.0,
            wet: 0.25,
            loose: 0.5,
            soaks: 80.0,
            moist: 0.5,
        }
    }

    /// Places in equal angles, `side` of them along a face.
    fn places(side: usize) -> impl Iterator<Item = V3> {
        let at = move |k: usize| 2.0 * (k as f64 + 0.5) / side as f64 - 1.0;
        (0..6 * side * side)
            .map(move |k| direction(k / side / side, at(k % side), at(k / side % side)))
    }

    #[test]
    fn a_cell_has_the_mean_of_its_ground() {
        let land = Land::of(8, places(32).map(|up| (up, half(up)))).unwrap();
        let grid = crate::Grid::new(8, 1.0e6);
        for up in &grid.up {
            // Of the cells, two rows of each face have both.
            if up[0].abs() > 0.2 {
                assert_eq!(land.at(*up), half(*up));
            }
        }
        // Half of all is sea, in any cells.
        for land in [land.in_cells(4).unwrap(), land] {
            let sum: f64 = land.ground.iter().map(|ground| ground.wet).sum();
            let mean = sum / land.ground.len() as f64;
            assert!((mean - 0.625).abs() < 1e-9, "{mean}");
        }
        assert!(Land::of(8, places(4).map(|up| (up, half(up)))).is_none());
    }

    #[test]
    fn the_air_stays_where_it_is_over_new_ground() {
        let new = || Weather::new(8, Planet::earth(), Climate::default(), 5, |_| Ground::SEA);
        let (before, mut after) = (new(), new());
        after.lay(half);
        let top = |w: &Weather, cell: usize| w.air[cell].thick[0] + w.heights[cell];
        for cell in 0..before.grid.cells() {
            assert!((top(&before, cell) - top(&after, cell)).abs() < 1e-9);
            assert_eq!(before.air[cell].thick[1], after.air[cell].thick[1]);
            assert_eq!(after.ground[cell], half(after.grid.up[cell]));
        }
        let seconds = after.longest_step();
        (0..50).for_each(|_| after.step(seconds));
        assert!(after.air.iter().all(|air| air.wind(0)[0].abs() < 60.0));
    }
}
