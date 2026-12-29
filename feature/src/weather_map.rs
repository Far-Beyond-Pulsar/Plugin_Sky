//! The regions of a planet's weather as a game simulates them, for the passes
//! that draw the clouds and for the game that asks about them
//! ([`crate::weather::over`]): what `shaders/cloud_planet_weather.wgsl` makes
//! from a formula when nobody does.
//!
//! The planet is a cube blown up to a sphere (`weather_sim::Grid`), and each face
//! has cells of the next ones round it (`weather_sim::Faces`). A map holds two
//! times, and the game says how far it is from one to the other.
//!
//! The clouds of a cell are not the same all over it. What is finer is noise, not
//! over the place but over where the air there was some days ago
//! (`weather_sim::Pattern`): so the simulated wind stirs it.

use std::sync::Arc;

use glam::{DVec3, Vec3};
pub use weather_sim::Faces;
use weather_sim::{between, Pattern, BORDER, SUBSTANCES};

use crate::weather::{fbm, gradient_noise};

// These are in `shaders/cloud_planet_weather.wgsl` too.
/// The largest anomaly that a map holds.
const WEATHER_ANOMALY: f32 = 4.0;
/// What the largest anomalies come to: a sky without a gap, or without a cloud,
/// is that in a cell, and has some of the other in it.
const WEATHER_MOST: f32 = 1.1;
/// The highest the clouds' base is in its band: over it they still have room.
const WEATHER_LIFT: f32 = 0.6;
/// How much the finer patterns add to it, about.
const WEATHER_FINE: f32 = 0.65;
/// How much more or less cirrus they bring.
const WEATHER_STREAKS: f32 = 0.8;

/// The weather of one region, in the order the maps of the passes have it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Region {
    /// How much cloudier (above 0) or clearer than its mean cover each deck of
    /// clouds is: the cloud layer, the first deck beside it, and those after
    /// that.
    pub anomalies: [f32; SUBSTANCES],
    /// How much high cirrus there is, 0 to 1.
    pub cirrus: f32,
    /// 0 sheets, 1 heaps and towers.
    pub regime: f32,
    /// 0 cloudy cells with clear lanes between them, 1 clear cells ringed by
    /// clouds.
    pub open: f32,
    /// How far up its band the base of the cloud layer is, 0 to 1. No more than
    /// 0.6 shows.
    pub lift: f32,
}

impl Region {
    fn numbers(self) -> [f32; 8] {
        let [a, b, c] = self.anomalies.map(|anomaly| anomaly / WEATHER_ANOMALY);
        [a, b, c, self.cirrus, self.regime, self.open, self.lift, 0.0]
    }

    fn of([a, b, c, cirrus, regime, open, lift, _]: [f32; 8]) -> Self {
        let share = |v: f32| v.clamp(0.0, 1.0);
        Self {
            anomalies: [a, b, c].map(|anomaly| anomaly * WEATHER_ANOMALY),
            cirrus: share(cirrus),
            regime: share(regime),
            open: share(open),
            lift: lift.clamp(0.0, WEATHER_LIFT),
        }
    }
}

/// Eight numbers of -1 to 1 in 16 bits each.
fn packed(numbers: [f32; 8]) -> [u32; 4] {
    let one = |v: f32| u32::from((v.clamp(-1.0, 1.0) * 32_767.0).round() as i16 as u16);
    std::array::from_fn(|i| one(numbers[2 * i]) | one(numbers[2 * i + 1]) << 16)
}

fn unpacked(row: [u32; 4]) -> [f32; 8] {
    let one = |v: u32| (f32::from(v as u16 as i16) / 32_767.0).max(-1.0);
    std::array::from_fn(|i| one(row[i / 2] >> (16 * (i % 2))))
}

/// Of the rows of a map's cell the one of where its air was.
const ORIGINS: usize = 2;
const ROWS: usize = 3;

/// How much of an `anomaly` of a whole cell shows.
pub fn shown(anomaly: f32) -> f32 {
    WEATHER_MOST * (anomaly / WEATHER_MOST).tanh()
}

/// The finer patterns of the clouds at two times.
pub struct Fine<'a> {
    /// How many of the largest there are in the planet's radius.
    pub waves: f32,
    /// 0 none of them, 1 as on a large planet.
    pub strength: f32,
    pub stirred: [&'a [Pattern; 2]; 2],
}

/// What is the same for all cells of a map. The first two rows of its cells hold
/// it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Head {
    waves: f32,
    seeds: [u32; 2],
    /// Of both patterns, at the earlier and at the later time.
    shows: [[f32; 2]; 2],
}

impl Head {
    const ROWS: usize = 2;

    fn of(fine: &Fine) -> Self {
        let [earlier, later] = fine.stirred;
        let shows = [0, 1].map(|time| {
            let shows = [0, 1].map(|k| {
                // One that was made since then did not show yet.
                let was = earlier[k].made == later[k].made;
                let pattern = &[earlier, later][time][k];
                if was || time == 1 {
                    pattern.shows()
                } else {
                    0.0
                }
            });
            // Two that both show half are as strong as one.
            let both = shows[0].hypot(shows[1]).max(1.0e-3);
            shows.map(|shows| fine.strength * shows / both)
        });
        Self {
            waves: fine.waves,
            // The octaves of one have seeds of their own from it on.
            seeds: [0, 1].map(|k| later[k].made.wrapping_mul(1013)),
            shows,
        }
    }

    fn rows(self) -> [[u32; 4]; Self::ROWS] {
        let [[a, b], [c, d]] = self.shows;
        [
            [self.waves.to_bits(), self.seeds[0], self.seeds[1], 0],
            [a, b, c, d].map(f32::to_bits),
        ]
    }

    fn read(rows: &[[u32; 4]]) -> Self {
        let [a, b, c, d] = rows[1].map(f32::from_bits);
        Self {
            waves: f32::from_bits(rows[0][0]),
            seeds: [rows[0][1], rows[0][2]],
            shows: [[a, b], [c, d]],
        }
    }
}

/// What the finer pattern of `seed` adds where the air was `from` (`fine_at` in
/// the shader), about -1 to 1.
fn fine_at(from: Vec3, waves: f32, seed: u32) -> f32 {
    let p = from * waves;
    // Bands of clouds, and all sizes of patches.
    let ridge = 1.0 - (gradient_noise(p * 1.7, seed.wrapping_add(77)).abs() * 2.2).min(1.0);
    2.0 * fbm(p, 6, seed) + 0.5 * ridge - 0.225
}

/// The regions of a planet at two times.
#[derive(Clone, Debug, PartialEq)]
pub struct WeatherMap {
    side: usize,
    /// The [`Head`], then [`ROWS`] for each cell: its region at the earlier and at
    /// the later time, and where the air of both patterns was at each.
    cells: Arc<[[u32; 4]]>,
}

impl WeatherMap {
    /// Of the regions of all cells, in their order, at two times.
    pub fn new(faces: &Faces, [earlier, later]: [&[Region]; 2], fine: Option<&Fine>) -> Self {
        let count = 6 * (faces.side() + 2 * BORDER).pow(2);
        let mut cells = Vec::with_capacity(Head::ROWS + ROWS * count);
        cells.extend(fine.map(Head::of).unwrap_or_default().rows());
        let regions = [earlier, later].map(|time| faces.with_borders(|cell| time[cell].numbers()));
        let [earlier, later] = regions;
        for (earlier, later) in earlier.zip(later) {
            cells.extend([packed(earlier), packed(later), [0; 4]]);
        }
        if let Some(fine) = fine {
            for k in 0..2 {
                let [earlier, later] = fine.stirred.map(|patterns| &patterns[k]);
                // One that was made since the earlier time does not show there.
                let was = [earlier, later][usize::from(earlier.made != later.made)];
                let from = faces.with_borders(|cell| {
                    let ([a, b, c], [d, e, f]) = (was.from[cell], later.from[cell]);
                    [a, b, c, d, e, f]
                });
                for (cell, [a, b, c, d, e, f]) in from.enumerate() {
                    let ([x, y], [z, w]) =
                        (weather_sim::flat([a, b, c]), weather_sim::flat([d, e, f]));
                    let at = &mut cells[Head::ROWS + ROWS * cell + ORIGINS];
                    let [low, high, ..] = packed([x, y, z, w, 0.0, 0.0, 0.0, 0.0]);
                    [at[2 * k], at[2 * k + 1]] = [low, high];
                }
            }
        }
        Self {
            side: faces.side(),
            cells: cells.into(),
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
        let mix = |a: f32, b: f32| a + (b - a) * later;
        let told = between(self.side, towards.to_array(), |cell| {
            let row = Head::ROWS + ROWS * cell;
            let [earlier, now] = [row, row + 1].map(|row| unpacked(self.cells[row]));
            std::array::from_fn(|k| mix(earlier[k], now[k]))
        });
        let mut region = Region::of(told);
        region.anomalies = region.anomalies.map(shown);
        let head = Head::read(&self.cells);
        let fine = |k: usize| {
            let shows = mix(head.shows[0][k], head.shows[1][k]);
            if shows <= 0.0 {
                return 0.0;
            }
            let from = between(self.side, towards.to_array(), |cell| {
                let at = self.cells[Head::ROWS + ROWS * cell + ORIGINS];
                let [x, y, z, w, ..] = unpacked([at[2 * k], at[2 * k + 1], 0, 0]);
                let (was, is) = (weather_sim::round([x, y]), weather_sim::round([z, w]));
                [0, 1, 2].map(|k| mix(was[k], is[k]))
            });
            let from = Vec3::from_array(from).normalize_or(Vec3::Y);
            shows * fine_at(from, head.waves, head.seeds[k])
        };
        let fine = fine(0) + fine(1);
        // One wind stirs them all.
        region.anomalies = region
            .anomalies
            .map(|anomaly| anomaly + WEATHER_FINE * fine);
        region.cirrus = (region.cirrus * (1.0 + WEATHER_STREAKS * fine)).clamp(0.0, 1.0);
        region
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth weather over the whole planet.
    fn smooth(at: [f64; 3]) -> Region {
        let [x, y, z] = at.map(|v| v as f32);
        Region {
            anomalies: [1.5 * x * y - z, z - x, 1.2 * y],
            regime: 0.5 + 0.4 * z,
            cirrus: 0.5 - 0.4 * x,
            open: 0.5 + 0.4 * y,
            lift: 0.3 - 0.2 * z,
        }
    }

    #[test]
    fn a_map_is_smooth_over_the_edges_of_its_faces() {
        const SIDE: usize = 24;
        let grid = weather_sim::Grid::new(SIDE, 1.0);
        let regions: Vec<_> = (0..grid.cells()).map(|c| smooth(grid.up(c))).collect();
        let none = vec![Region::default(); regions.len()];
        let map = WeatherMap::new(&Faces::new(SIDE), [&none, &regions], None);
        for i in 0..4000 {
            let (z, a) = (
                (f64::from(i) + 0.5) / 2000.0 - 1.0,
                f64::from(i) * 2.399_963,
            );
            let s = (1.0 - z * z).sqrt();
            let up = DVec3::new(s * a.cos(), z, s * a.sin());
            let (is, mut known) = (map.at(up, 1.0), smooth(up.to_array()));
            known.anomalies = known.anomalies.map(shown);
            let off = is.numbers().into_iter().zip(known.numbers());
            let off = off.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            // A cell is 0.065 across: the field turns by 0.0005 in that.
            assert!(off < 0.003, "{off} at {up}: {is:?} {known:?}");
            let half = map.at(up, 0.5).regime;
            assert!((half - 0.5 * is.regime).abs() < 1e-3);
        }
    }

    #[test]
    fn the_shaders_have_the_same_numbers() {
        let source = include_str!("shaders/cloud_planet_weather.wgsl");
        for own in [
            format!("const WEATHER_BORDER: u32 = {BORDER}u;"),
            format!("const WEATHER_HEAD: u32 = {}u;", Head::ROWS),
            format!("const WEATHER_ROWS: u32 = {ROWS}u;"),
            format!("const WEATHER_LIFT: f32 = {WEATHER_LIFT};"),
            format!("const WEATHER_ANOMALY: f32 = {WEATHER_ANOMALY:.1};"),
            format!("const WEATHER_MOST: f32 = {WEATHER_MOST};"),
            format!("const WEATHER_FINE: f32 = {WEATHER_FINE};"),
            format!("const WEATHER_STREAKS: f32 = {WEATHER_STREAKS};"),
        ] {
            assert!(source.contains(&own), "{own}");
        }
    }
}
