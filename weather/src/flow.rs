//! How the two layers of air flow, and carry water with them.
//!
//! Each layer is a shallow fluid on the turning planet. What crosses a side
//! between two cells leaves one and enters the other, so neither air nor water
//! is made or lost. What is known at the cells' middles is carried to the sides
//! along its slope, and where the two answers there differ, the waves that
//! would run from the difference decide, so the grid's own noise dies out and
//! the weather does not.

use crate::grid::Grid;
use crate::math::{V3, add, cross, dot, level, scale};
use crate::physics::SUBSTANCES;
use crate::weather::{Air, Planet};

/// What is carried to the sides, in one row so that the machine works on all of
/// it at once: each layer's pressure, thickness and wind (three numbers), then
/// the vapour and the cloud of each substance in the lower one (kg/m³).
type Row = [f32; 16];
const PRESSURE: usize = 0;
const THICK: usize = 2;
const WIND: [usize; 2] = [4, 7];
const VAPOUR: usize = 10;
const CLOUD: usize = VAPOUR + SUBSTANCES;
const _: () = assert!(CLOUD + SUBSTANCES == 16);

/// Memory for a step, kept between steps.
#[derive(Default)]
pub(crate) struct Room {
    values: Vec<Row>,
    /// Of each value, along x, y and z.
    slopes: Vec<[Row; 3]>,
    pub rate: Vec<Air>,
}

fn row(planet: &Planet, gravity_between: f64, ground: f64, air: &Air) -> Row {
    let [low, high] = air.thick;
    let both = planet.gravity_of_all() * (low + high + ground - planet.air);
    let [a, b] = [
        scale(air.flow[0], 1.0 / low),
        scale(air.flow[1], 1.0 / high),
    ];
    let mut row = [0.0; 16];
    row[PRESSURE] = (both - gravity_between * high) as f32;
    row[PRESSURE + 1] = both as f32;
    row[THICK] = low as f32;
    row[THICK + 1] = high as f32;
    for k in 0..3 {
        row[WIND[0] + k] = a[k] as f32;
        row[WIND[1] + k] = b[k] as f32;
    }
    for i in 0..SUBSTANCES {
        row[VAPOUR + i] = (air.vapour[i] / low) as f32;
        row[CLOUD + i] = (air.cloud[i] / low) as f32;
    }
    row
}

/// The slopes of all values over a cell.
fn slope(values: &[Row], here: &Row, weights: &[[f32; 3]; 4], neighbours: [u32; 4]) -> [Row; 3] {
    let mut out = [[0.0; 16]; 3];
    for (weight, next) in weights.iter().zip(neighbours) {
        let next = &values[next as usize];
        for (out, weight) in out.iter_mut().zip(weight) {
            for i in 0..16 {
                out[i] += weight * (next[i] - here[i]);
            }
        }
    }
    out
}

/// All values at a side, `from` a cell's middle.
fn carried(here: &Row, slopes: &[Row; 3], from: [f32; 3]) -> Row {
    let mut out = *here;
    for (slope, from) in slopes.iter().zip(from) {
        for i in 0..16 {
            out[i] += slope[i] * from;
        }
    }
    out
}

/// How the air changes in a second, over the `ground` in its way. What is `held`
/// up by streams below ([`crate::physics::Held::sides`]) is no wave: the grid
/// lets it stand.
pub(crate) fn rates(
    grid: &Grid,
    planet: &Planet,
    ground: &[f64],
    held: &[f32],
    air: &[Air],
    room: &mut Room,
) {
    let cells = grid.cells();
    room.values.clear();
    let between = planet.gravity_between();
    room.values.extend(
        air.iter()
            .zip(ground)
            .map(|(air, ground)| row(planet, between, *ground, air)),
    );
    let values = &room.values;
    room.slopes.clear();
    room.slopes.extend((0..cells).map(|cell| {
        slope(
            values,
            &values[cell],
            &grid.slopes[cell],
            grid.neighbours[cell],
        )
    }));
    let slopes = &room.slopes;

    room.rate.clear();
    room.rate.resize(cells, Air::default());
    let rate = &mut room.rate;
    let speed = planet.wave_speed() as f32;
    for (side, edge) in grid.edges.iter().enumerate() {
        let held = [held.get(side).copied().unwrap_or(0.0), 0.0];
        let (a, b) = (edge.a as usize, edge.b as usize);
        let (va, vb) = (&values[a], &values[b]);
        let mut at_a = carried(va, &slopes[a], edge.from_a);
        let mut at_b = carried(vb, &slopes[b], edge.from_b);
        // No more and no less than the two cells have, and at most twice what
        // the cell itself has: a cell can not give more than it holds.
        for i in [THICK, THICK + 1].into_iter().chain(VAPOUR..16) {
            let (least, most) = (va[i].min(vb[i]), va[i].max(vb[i]));
            at_a[i] = at_a[i].max(least).min(most.min(2.0 * va[i]));
            at_b[i] = at_b[i].max(least).min(most.min(2.0 * vb[i]));
        }
        let normal = edge.normal;
        let along = |row: &Row, l: usize| {
            let w = WIND[l];
            row[w] * normal[0] + row[w + 1] * normal[1] + row[w + 2] * normal[2]
        };
        for l in 0..2 {
            let (across_a, across_b) = (along(&at_a, l), along(&at_b, l));
            let (pressure_a, pressure_b) = (at_a[PRESSURE + l], at_b[PRESSURE + l]);
            let across =
                0.5 * (across_a + across_b) + 0.5 * (pressure_a - pressure_b - held[l]) / speed;
            let pressure = 0.5 * (pressure_a + pressure_b) + 0.5 * speed * (across_a - across_b);
            let from = if across > 0.0 { &at_a } else { &at_b };
            let long = edge.long;
            let air = f64::from(across * long * from[THICK + l]);
            // The pressure on each cell, less its own: that alone pushes nothing.
            let push = |v: &Row| v[THICK + l] * long * (pressure - v[PRESSURE + l]);
            let (push_a, push_b) = (push(va), push(vb));
            rate[a].thick[l] -= air;
            rate[b].thick[l] += air;
            for k in 0..3 {
                let carried = air * f64::from(from[WIND[l] + k]);
                rate[a].flow[l][k] -= carried + f64::from(push_a * normal[k]);
                rate[b].flow[l][k] += carried + f64::from(push_b * normal[k]);
            }
            if l == 0 {
                for i in 0..SUBSTANCES {
                    let vapour = air * f64::from(from[VAPOUR + i]);
                    let cloud = air * f64::from(from[CLOUD + i]);
                    rate[a].vapour[i] -= vapour;
                    rate[b].vapour[i] += vapour;
                    rate[a].cloud[i] -= cloud;
                    rate[b].cloud[i] += cloud;
                }
            }
        }
    }
    for (cell, rate) in rate.iter_mut().enumerate() {
        let part = 1.0 / grid.area[cell];
        let up: V3 = grid.up[cell];
        let turning = 2.0 * planet.turning * dot(planet.axis, up);
        for l in 0..2 {
            rate.thick[l] *= part;
            let aside = scale(cross(up, air[cell].flow[l]), -turning);
            // The wind stays level as it goes round the planet.
            rate.flow[l] = level(add(scale(rate.flow[l], part), aside), up);
        }
        for i in 0..SUBSTANCES {
            rate.vapour[i] *= part;
            rate.cloud[i] *= part;
        }
    }
}
