//! The regions of a planet's weather as a game simulates them, for the passes
//! that draw the clouds and for the game that asks about them
//! ([`crate::weather::over`]): what `shaders/cloud_planet_weather.wgsl` makes
//! from a formula when nobody does.
//!
//! The planet is a cube blown up to a sphere (`weather_sim::Grid`). Each face
//! has two more cells round it, taken from the faces next to it, so that a
//! smooth curve through the cells needs no other face. A map holds two times,
//! and the game says how far it is from one to the other.

use std::sync::Arc;

use glam::DVec3;

/// Cells round each face that are the next faces' (`WEATHER_BORDER` in
/// `shaders/cloud_planet_weather.wgsl`).
const BORDER: usize = 2;
/// The largest anomaly that a map holds (`WEATHER_ANOMALY` there).
const ANOMALY: f32 = 4.0;

/// The weather of one region, in the order the map of the passes has it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Region {
    /// How much cloudier (above 0) or clearer than the layer's mean cover.
    pub anomaly: f32,
    /// 0 sheets, 1 heaps and towers.
    pub regime: f32,
    /// How much high cirrus there is, 0 to 1.
    pub cirrus: f32,
    /// 0 cloudy cells with clear lanes between them, 1 clear cells ringed by
    /// clouds.
    pub open: f32,
}

impl Region {
    fn numbers(self) -> [f32; 4] {
        [self.anomaly / ANOMALY, self.regime, self.cirrus, self.open]
    }

    fn of([anomaly, regime, cirrus, open]: [f32; 4]) -> Self {
        let share = |v: f32| v.clamp(0.0, 1.0);
        Self {
            anomaly: anomaly * ANOMALY,
            regime: share(regime),
            cirrus: share(cirrus),
            open: share(open),
        }
    }
}

/// Four numbers of -1 to 1 in 16 bits each.
fn packed(numbers: [f32; 4]) -> [u32; 2] {
    let one = |v: f32| u32::from((v.clamp(-1.0, 1.0) * 32_767.0).round() as i16 as u16);
    let [a, b, c, d] = numbers.map(one);
    [a | b << 16, c | d << 16]
}

fn unpacked([low, high]: [u32; 2]) -> [f32; 4] {
    let one = |v: u32| (f32::from(v as u16 as i16) / 32_767.0).max(-1.0);
    [one(low), one(low >> 16), one(high), one(high >> 16)]
}

/// Which cells of a planet each one of a map with borders is made of.
pub struct Borders {
    side: usize,
    of: Vec<[(u32, f32); 4]>,
}

impl Borders {
    /// For faces of `side` x `side` cells.
    pub fn new(side: usize) -> Self {
        let wide = side + 2 * BORDER;
        let mut of = Vec::with_capacity(6 * wide * wide);
        let place = |k: usize| 2.0 * (k as f64 + 0.5 - BORDER as f64) / side as f64 - 1.0;
        let own = BORDER..side + BORDER;
        for face in 0..6 {
            for (y, x) in (0..wide).flat_map(|y| (0..wide).map(move |x| (y, x))) {
                if own.contains(&x) && own.contains(&y) {
                    let cell = (face * side + y - BORDER) * side + x - BORDER;
                    of.push([(cell as u32, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)]);
                    continue;
                }
                let towards = weather_sim::direction(face, place(x), place(y));
                let (face, u, v) = weather_sim::place(towards);
                // The cells on both sides, and how far it is to the later one.
                let between = |t: f64| {
                    let at = ((t + 1.0) * 0.5 * side as f64 - 0.5).clamp(0.0, (side - 1) as f64);
                    let first = at.floor();
                    let next = (first as usize + 1).min(side - 1);
                    [(first as usize, 1.0 - (at - first)), (next, at - first)]
                };
                let (columns, rows) = (between(u), between(v));
                of.push([(0, 0), (1, 0), (0, 1), (1, 1)].map(|(i, j)| {
                    let ((x, a), (y, b)) = (columns[i], rows[j]);
                    (((face * side + y) * side + x) as u32, (a * b) as f32)
                }));
            }
        }
        Self { side, of }
    }
}

/// The regions of a planet at two times.
#[derive(Clone, Debug, PartialEq)]
pub struct WeatherMap {
    side: usize,
    /// Each cell at the earlier and at the later time.
    cells: Arc<[[u32; 4]]>,
}

impl WeatherMap {
    /// Of the regions of all cells, in their order, at two times.
    pub fn new(borders: &Borders, earlier: &[Region], later: &[Region]) -> Self {
        let mixed = |regions: &[Region], parts: &[(u32, f32); 4]| {
            let mut sum = [0.0; 4];
            for (cell, part) in parts.iter().filter(|(_, part)| *part > 0.0) {
                let region = regions[*cell as usize].numbers();
                for (sum, value) in sum.iter_mut().zip(region) {
                    *sum += part * value;
                }
            }
            packed(sum)
        };
        let cells = borders.of.iter().map(|parts| {
            let ([a, b], [c, d]) = (mixed(earlier, parts), mixed(later, parts));
            [a, b, c, d]
        });
        Self {
            side: borders.side,
            cells: cells.collect(),
        }
    }

    /// As the passes read them (`weather_cells` in
    /// `shaders/cloud_planet_weather.wgsl`): faces, then rows.
    pub fn cells(&self) -> &Arc<[[u32; 4]]> {
        &self.cells
    }

    /// The region in a direction from the planet's centre, `later` of the way
    /// from the earlier time to the later one.
    pub fn at(&self, towards: DVec3, later: f32) -> Region {
        let (face, u, v) = weather_sim::place(towards.to_array());
        let wide = self.side + 2 * BORDER;
        let curve = |t: f64| {
            let at = (t + 1.0) * 0.5 * self.side as f64 + BORDER as f64 - 0.5;
            let first = at.floor();
            (first as usize - 1, through(at as f32 - first as f32))
        };
        let ((x, across), (y, down)) = (curve(u), curve(v));
        let mut sum = [0.0; 4];
        for (j, row) in down.iter().enumerate() {
            for (i, column) in across.iter().enumerate() {
                let [a, b, c, d] = self.cells[(face * wide + y + j) * wide + x + i];
                let (earlier, now) = (unpacked([a, b]), unpacked([c, d]));
                for (k, sum) in sum.iter_mut().enumerate() {
                    *sum += row * column * (earlier[k] + (now[k] - earlier[k]) * later);
                }
            }
        }
        Region::of(sum)
    }
}

/// How much of each of four cells in a row there is `t` of the way from the
/// second to the third: a smooth curve through all of them (Catmull-Rom).
fn through(t: f32) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth weather over the whole planet.
    fn smooth(at: [f64; 3]) -> Region {
        let [x, y, z] = at.map(|v| v as f32);
        Region {
            anomaly: 1.5 * x * y - z,
            regime: 0.5 + 0.4 * z,
            cirrus: 0.5 - 0.4 * x,
            open: 0.5 + 0.4 * y,
        }
    }

    #[test]
    fn a_map_is_smooth_over_the_edges_of_its_faces() {
        const SIDE: usize = 24;
        let grid = weather_sim::Grid::new(SIDE, 1.0);
        let regions: Vec<_> = (0..grid.cells()).map(|c| smooth(grid.up(c))).collect();
        let none = vec![Region::default(); regions.len()];
        let map = WeatherMap::new(&Borders::new(SIDE), &none, &regions);
        for i in 0..4000 {
            let (z, a) = (
                (f64::from(i) + 0.5) / 2000.0 - 1.0,
                f64::from(i) * 2.399_963,
            );
            let s = (1.0 - z * z).sqrt();
            let up = DVec3::new(s * a.cos(), z, s * a.sin());
            let (is, known) = (map.at(up, 1.0), smooth(up.to_array()));
            let off = is.numbers().into_iter().zip(known.numbers());
            let off = off.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            // A cell is 0.065 across: the field turns by 0.0005 in that.
            assert!(off < 0.003, "{off} at {up}: {is:?} {known:?}");
            let half = map.at(up, 0.5).anomaly;
            assert!((half - 0.5 * is.anomaly).abs() < 1e-3);
        }
    }

    #[test]
    fn the_shaders_have_the_same_border() {
        let source = include_str!("shaders/cloud_planet_weather.wgsl");
        for own in [
            format!("const WEATHER_BORDER: u32 = {BORDER}u;"),
            format!("const WEATHER_ANOMALY: f32 = {ANOMALY:.1};"),
        ] {
            assert!(source.contains(&own), "{own}");
        }
    }
}
