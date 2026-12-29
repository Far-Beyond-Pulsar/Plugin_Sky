//! The cells round the planet: six faces of a cube, blown up to a sphere, each
//! of `n` x `n` cells of about the same size. The faces have no seams: a cell
//! knows its four neighbours and nothing of faces, and vectors are the
//! planet's, not a face's.

use std::collections::HashMap;

use crate::math::{V3, add, cross, dot, length, level, scale, sub, unit};

/// One side between two cells.
pub(crate) struct Edge {
    pub a: u32,
    pub b: u32,
    /// m.
    pub long: f32,
    /// Level at its middle, from `a` to `b`, one long.
    pub normal: [f32; 3],
    /// From each cell's middle to the side's, level at the cell's (m).
    pub from_a: [f32; 3],
    pub from_b: [f32; 3],
}

pub struct Grid {
    pub(crate) n: usize,
    /// Up at each cell's middle.
    pub(crate) up: Vec<V3>,
    /// m².
    pub(crate) area: Vec<f64>,
    pub(crate) edges: Vec<Edge>,
    pub(crate) neighbours: Vec<[u32; 4]>,
    /// The slope of a value is the sum of these times how much more each
    /// neighbour has (least squares).
    pub(crate) slopes: Vec<[[f32; 3]; 4]>,
    /// The shortest way between two cells' middles, m.
    pub(crate) shortest: f64,
}

/// The direction of a point of face `face`; `u` and `v` run -1..1 over it, in
/// equal angles. The faces are a cube map's: +X -X +Y -Y +Z -Z.
///
/// Further than that it goes on over the next face.
pub fn direction(face: usize, u: f64, v: f64) -> V3 {
    let quarter = std::f64::consts::FRAC_PI_4;
    let (u, v) = ((u * quarter).tan(), (v * quarter).tan());
    unit(match face {
        0 => [1.0, -v, -u],
        1 => [-1.0, -v, u],
        2 => [u, 1.0, v],
        3 => [u, -1.0, -v],
        4 => [u, -v, 1.0],
        _ => [-u, -v, -1.0],
    })
}

/// The face that `towards` goes through, and where on it: the other way round
/// than [`direction`].
pub fn place(towards: V3) -> (usize, f64, f64) {
    let [x, y, z] = towards;
    let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
    let (face, u, v, w) = if ax >= ay && ax >= az {
        if x > 0.0 {
            (0, -z, -y, ax)
        } else {
            (1, z, -y, ax)
        }
    } else if ay >= az {
        if y > 0.0 {
            (2, x, z, ay)
        } else {
            (3, x, -z, ay)
        }
    } else if z > 0.0 {
        (4, x, -y, az)
    } else {
        (5, -x, -y, az)
    };
    let angle = |t: f64| (t / w).atan() / std::f64::consts::FRAC_PI_4;
    (face, angle(u), angle(v))
}

/// The cell that `towards` goes through ([`Grid::at`]), of a planet with `side`
/// cells along a face.
pub fn cell_at(side: usize, towards: V3) -> usize {
    let (face, u, v) = place(towards);
    let index = |t: f64| (((t + 1.0) * 0.5 * side as f64) as usize).min(side - 1);
    (face * side + index(v)) * side + index(u)
}

/// The four cells round `towards`, of a planet with `side` cells along a face,
/// and how much of each there is there: what is between them goes over from one
/// to the next.
pub fn around(side: usize, towards: V3) -> [(usize, f64); 4] {
    let (face, u, v) = place(towards);
    let n = side as f64;
    let before = |t: f64| {
        let at = (t + 1.0) * 0.5 * n - 0.5;
        (at.floor(), at - at.floor())
    };
    let ((x, right), (y, down)) = (before(u), before(v));
    [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].map(|(i, j)| {
        // Past the edge it is a cell of the next face.
        let middle = |first: f64, later: f64| 2.0 * (first + later + 0.5) / n - 1.0;
        let cell = cell_at(side, direction(face, middle(x, i), middle(y, j)));
        let part = |share: f64, later: f64| if later > 0.0 { share } else { 1.0 - share };
        (cell, part(right, i) * part(down, j))
    })
}

fn single(v: V3) -> [f32; 3] {
    v.map(|x| x as f32)
}

/// The area of the triangle on the unit sphere.
fn triangle(a: V3, b: V3, c: V3) -> f64 {
    let volume = dot(a, cross(b, c)).abs();
    2.0 * volume.atan2(1.0 + dot(a, b) + dot(b, c) + dot(c, a))
}

impl Grid {
    /// `n` x `n` cells on each of the six faces of a planet of `radius` metres.
    pub fn new(n: usize, radius: f64) -> Self {
        let count = 6 * n * n;
        let at = |i: usize| 2.0 * i as f64 / n as f64 - 1.0;
        let mut up = Vec::with_capacity(count);
        let mut area = Vec::with_capacity(count);
        // The two cells at each side, by the side's middle.
        let mut sides: HashMap<[i64; 3], (u32, V3, V3)> = HashMap::new();
        let mut edges = Vec::with_capacity(2 * count);
        let mut neighbours = vec![[u32::MAX; 4]; count];
        for face in 0..6 {
            for j in 0..n {
                for i in 0..n {
                    let cell = up.len() as u32;
                    let corner = |a: usize, b: usize| direction(face, at(i + a), at(j + b));
                    let corners = [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)];
                    let sum = corners.into_iter().fold([0.0; 3], add);
                    up.push(unit(sum));
                    let [a, b, c, d] = corners;
                    area.push((triangle(a, b, c) + triangle(a, c, d)) * radius * radius);
                    for k in 0..4 {
                        let (p, q) = (corners[k], corners[(k + 1) % 4]);
                        let middle = unit(add(p, q));
                        let key = middle.map(|x| (x * 1e7).round() as i64);
                        let Some((other, ..)) = sides.remove(&key) else {
                            sides.insert(key, (cell, p, q));
                            continue;
                        };
                        let long = radius * length(cross(p, q)).atan2(dot(p, q));
                        let across = unit(cross(p, q));
                        let towards = sub(up[cell as usize], up[other as usize]);
                        let across = if dot(across, towards) < 0.0 {
                            scale(across, -1.0)
                        } else {
                            across
                        };
                        let from = |cell: u32| {
                            let up = up[cell as usize];
                            single(scale(level(sub(middle, up), up), radius))
                        };
                        edges.push(Edge {
                            a: other,
                            b: cell,
                            long: long as f32,
                            normal: single(across),
                            from_a: from(other),
                            from_b: from(cell),
                        });
                        for (cell, next) in [(other, cell), (cell, other)] {
                            let free = neighbours[cell as usize]
                                .iter_mut()
                                .find(|n| **n == u32::MAX);
                            *free.expect("a cell has four sides") = next;
                        }
                    }
                }
            }
        }
        assert!(sides.is_empty(), "a side with one cell");
        let mut shortest = f64::MAX;
        let slopes = (0..count)
            .map(|cell| {
                let here = up[cell];
                let away = neighbours[cell].map(|next| {
                    let next = up[next as usize];
                    // As long as the way over the ground.
                    let flat = level(sub(next, here), here);
                    let long = radius * length(cross(here, next)).atan2(dot(here, next));
                    shortest = shortest.min(long);
                    scale(unit(flat), long)
                });
                slope_weights(here, away).map(single)
            })
            .collect();
        Self {
            n,
            up,
            area,
            edges,
            neighbours,
            slopes,
            shortest,
        }
    }

    /// How many cells.
    pub fn cells(&self) -> usize {
        self.up.len()
    }

    /// Cells along a side of a face.
    pub fn side(&self) -> usize {
        self.n
    }

    /// Up at the middle of `cell`: its direction from the planet's centre.
    pub fn up(&self, cell: usize) -> V3 {
        self.up[cell]
    }

    /// The area of `cell`, m².
    pub fn area(&self, cell: usize) -> f64 {
        self.area[cell]
    }

    /// Puts the `values` of all cells into `soft`, each half its own and half of
    /// those round it. An edge that goes slantwise over the cells has no steps
    /// then.
    pub fn soften(&self, values: &[f64], soft: &mut Vec<f64>) {
        soft.clear();
        soft.extend(self.neighbours.iter().zip(values).map(|(next, own)| {
            let round = next.iter().map(|next| values[*next as usize]);
            0.5 * own + 0.125 * round.sum::<f64>()
        }));
    }

    /// `times` a value of each cell is carried to the sides along its slope: how
    /// much more than the second cell's the first one's is there.
    pub(crate) fn apart(&self, values: &[f64], times: f64) -> Vec<f32> {
        let carried = |cell: u32, from: [f32; 3]| {
            let cell = cell as usize;
            let mut sum = values[cell];
            for (weight, next) in self.slopes[cell].iter().zip(self.neighbours[cell]) {
                let more = values[next as usize] - values[cell];
                let along: f32 = weight.iter().zip(from).map(|(w, f)| w * f).sum();
                sum += more * f64::from(along);
            }
            sum * times
        };
        let sides = self.edges.iter();
        sides
            .map(|edge| (carried(edge.a, edge.from_a) - carried(edge.b, edge.from_b)) as f32)
            .collect()
    }

    /// The cell that `direction` from the planet's centre is in. Cells are in
    /// the order of a cube map's texels: faces, then rows.
    pub fn at(&self, direction: V3) -> usize {
        cell_at(self.n, direction)
    }
}

/// Least squares over the level plane at `up`.
fn slope_weights(up: V3, away: [V3; 4]) -> [V3; 4] {
    let x = unit(level(
        if up[0].abs() < 0.7 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        },
        up,
    ));
    let y = cross(up, x);
    let flat = away.map(|a| [dot(a, x), dot(a, y)]);
    let sum = |f: &dyn Fn(&[f64; 2]) -> f64| flat.iter().map(f).sum::<f64>();
    let (xx, xy, yy) = (
        sum(&|a| a[0] * a[0]),
        sum(&|a| a[0] * a[1]),
        sum(&|a| a[1] * a[1]),
    );
    let det = xx * yy - xy * xy;
    flat.map(|[a, b]| {
        add(
            scale(x, (yy * a - xy * b) / det),
            scale(y, (xx * b - xy * a) / det),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_between_cells_is_smooth() {
        const SIDE: usize = 24;
        let grid = Grid::new(SIDE, 1.0);
        let field = |[x, y, z]: V3| x * y - 0.5 * z;
        let mut last = None;
        // Round the planet, over the edges of four faces and near two corners.
        for i in 0..20_000 {
            let a = f64::from(i) * std::f64::consts::TAU / 20_000.0;
            let up = crate::math::unit([a.cos(), 0.68 * (2.0 * a).sin(), a.sin()]);
            let round = around(SIDE, up);
            let parts: f64 = round.iter().map(|(_, part)| part).sum();
            assert!((parts - 1.0).abs() < 1e-12);
            let is: f64 = round
                .iter()
                .map(|(c, part)| part * field(grid.up(*c)))
                .sum();
            // A cell is 0.065 across.
            assert!((is - field(up)).abs() < 0.02, "{is} at {up:?}");
            // 1/3000 of the way round changes the field by less than 0.001.
            let step = last.map_or(0.0, |last: f64| (is - last).abs());
            assert!(step < 0.012, "it jumps by {step} at {up:?}");
            last = Some(is);
        }
    }

    #[test]
    fn the_cells_cover_the_planet_once() {
        let grid = Grid::new(16, 1000.0);
        let whole = 4.0 * std::f64::consts::PI * 1e6;
        assert!((grid.area.iter().sum::<f64>() / whole - 1.0).abs() < 1e-12);
        let most = grid.area.iter().fold(0.0, |a: f64, b| a.max(*b));
        let least = grid.area.iter().fold(f64::MAX, |a, b| a.min(*b));
        assert!(most / least < 1.5, "{most} {least}");
        assert_eq!(grid.edges.len(), 2 * grid.cells());
    }

    #[test]
    fn a_cell_is_found_from_its_middle() {
        let grid = Grid::new(9, 1.0);
        for cell in 0..grid.cells() {
            assert_eq!(grid.at(grid.up(cell)), cell);
        }
    }

    #[test]
    fn the_slope_of_a_plane_is_its_own() {
        // The height over the equator of a sphere: its slope is known.
        let grid = Grid::new(32, 1.0);
        for cell in 0..grid.cells() {
            let up = grid.up[cell];
            let mut slope = [0.0; 3];
            for (weight, next) in grid.slopes[cell].iter().zip(grid.neighbours[cell]) {
                slope = add(
                    slope,
                    scale(weight.map(f64::from), grid.up[next as usize][1] - up[1]),
                );
            }
            let off = length(sub(slope, level([0.0, 1.0, 0.0], up)));
            assert!(off < 0.02, "{off}");
        }
    }
}
