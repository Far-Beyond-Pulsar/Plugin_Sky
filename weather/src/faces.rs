//! A smooth curve through the cells of the planet: each face of the cube with a
//! few cells of the faces next to it round it, so that it is read without
//! looking at another.

use crate::grid::{direction, place};
use crate::math::V3;

/// Cells round each face that are the next faces'.
pub const BORDER: usize = 2;

/// Which cells of a planet each one of faces with borders is made of.
pub struct Faces {
    side: usize,
    of: Vec<[(u32, f32); 4]>,
}

impl Faces {
    /// For faces of `side` x `side` cells.
    pub fn new(side: usize) -> Self {
        let wide = side + 2 * BORDER;
        let mut of = Vec::with_capacity(6 * wide * wide);
        let at = |k: usize| 2.0 * (k as f64 + 0.5 - BORDER as f64) / side as f64 - 1.0;
        let own = BORDER..side + BORDER;
        for face in 0..6 {
            for (y, x) in (0..wide).flat_map(|y| (0..wide).map(move |x| (y, x))) {
                if own.contains(&x) && own.contains(&y) {
                    let cell = (face * side + y - BORDER) * side + x - BORDER;
                    of.push([(cell as u32, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)]);
                    continue;
                }
                let (face, u, v) = place(direction(face, at(x), at(y)));
                let [column, row] = [u, v].map(|t| (t + 1.0) * 0.5 * side as f64 - 0.5);
                let cell = |x: usize, y: usize| ((face * side + y) * side + x) as u32;
                // The rows of two faces go on into each other: only along a row is
                // it between cells. Not so beyond a corner.
                of.push(match (whole(column, side), whole(row, side)) {
                    (_, Some(row)) if side >= 4 => {
                        along(column, side).map(|(x, part)| (cell(x, row), part))
                    }
                    (Some(column), _) if side >= 4 => {
                        along(row, side).map(|(y, part)| (cell(column, y), part))
                    }
                    _ => {
                        let (columns, rows) = (next(column, side), next(row, side));
                        [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(i, j)| {
                            let ((x, a), (y, b)) = (columns[i], rows[j]);
                            (cell(x, y), (a * b) as f32)
                        })
                    }
                });
            }
        }
        Self { side, of }
    }

    pub fn side(&self) -> usize {
        self.side
    }

    /// The directions that the cells' values are of, in the cells' order. A
    /// cell's middle by area ([`crate::Grid::up`]) is a hair off.
    pub fn middles(&self) -> impl Iterator<Item = V3> {
        let side = self.side;
        let at = move |k: usize| (2 * k + 1) as f64 / side as f64 - 1.0;
        (0..6 * side * side).map(move |cell| {
            let (row, x) = (cell / side, cell % side);
            direction(row / side, at(x), at(row % side))
        })
    }

    /// The faces with their borders, of the values of the planet's cells: faces,
    /// then rows.
    pub fn with_borders<const N: usize>(
        &self,
        value: impl Fn(usize) -> [f32; N],
    ) -> impl Iterator<Item = [f32; N]> {
        self.of.iter().map(move |parts| {
            let mut sum = [0.0; N];
            for (cell, part) in parts.iter().filter(|(_, part)| *part != 0.0) {
                for (sum, value) in sum.iter_mut().zip(value(*cell as usize)) {
                    *sum += part * value;
                }
            }
            sum
        })
    }
}

/// The cell of `side` in a row that `at` is the middle of, if it is one's.
fn whole(at: f64, side: usize) -> Option<usize> {
    let cell = at.round();
    let is = (at - cell).abs() < 1.0e-6 && (0.0..side as f64).contains(&cell);
    is.then_some(cell as usize)
}

/// The cells on both sides of `at`, and how much of each is there.
fn next(at: f64, side: usize) -> [(usize, f64); 2] {
    let at = at.clamp(0.0, (side - 1) as f64);
    let first = at as usize;
    let part = at - first as f64;
    [(first, 1.0 - part), ((first + 1).min(side - 1), part)]
}

/// The four cells of a row nearest to `at`, and how much of each is there on the
/// one curve of third order through them (Lagrange).
fn along(at: f64, side: usize) -> [(usize, f32); 4] {
    let first = (at.floor() - 1.0).clamp(0.0, (side - 4) as f64);
    let from = at - first;
    std::array::from_fn(|i| {
        let others = (0..4).filter(|j| *j != i).map(|j| j as f64);
        let part: f64 = others.map(|j| (from - j) / (i as f64 - j)).product();
        (first as usize + i, part as f32)
    })
}

/// The value in a direction from the planet's centre, from faces of `side` cells
/// [with borders](Faces::with_borders).
pub fn between<const N: usize>(
    side: usize,
    towards: V3,
    value: impl Fn(usize) -> [f32; N],
) -> [f32; N] {
    let (face, u, v) = place(towards);
    let wide = side + 2 * BORDER;
    let curve = |t: f64| {
        let at = (t + 1.0) * 0.5 * side as f64 + BORDER as f64 - 0.5;
        let first = at.floor();
        (first as usize - 1, through((at - first) as f32))
    };
    let ((x, across), (y, down)) = (curve(u), curve(v));
    let mut sum = [0.0; N];
    for (j, row) in down.iter().enumerate() {
        for (i, column) in across.iter().enumerate() {
            let value = value((face * wide + y + j) * wide + x + i);
            for (sum, value) in sum.iter_mut().zip(value) {
                *sum += row * column * value;
            }
        }
    }
    sum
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
