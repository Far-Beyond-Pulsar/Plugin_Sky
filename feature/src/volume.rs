//! The noise that the clouds' weather is made of (`shaders/cloud_noise.wgsl`,
//! `weather_kernel`), on the CPU: a volume that repeats, of fractal noise and of
//! cells. A game asks for the weather of thousands of places, each of which reads
//! 24 texels, so a texel is made when it is first read and kept, and so are the
//! random numbers it is made of: a megabyte for all skies, as they never change.

use std::sync::atomic::{AtomicU16, Ordering::Relaxed};
use std::sync::LazyLock;

use glam::{DVec3, Vec3};

use crate::weather::{around, gradients, hash3, lerp, slope, unit};

/// Texels along a side.
const TEXELS: i32 = 64;
/// The mean and spread of its fractal noise, and of its cells.
pub(crate) const FIELD: [f32; 4] = [0.5, 0.0919, 0.5189, 0.1356];
/// Cells along a side of each octave of the fractal noise, and its seed.
const OCTAVES: [(i32, u32); 4] = [(4, 11), (8, 12), (16, 13), (32, 14)];
/// Along a side of its two sizes of cells, and their seeds.
const CELLS: [(i32, u32); 2] = [(4, 23), (8, 29)];

static VOLUME: LazyLock<Volume> = LazyLock::new(Volume::new);

/// A value for each cell of a lattice that repeats.
struct Lattice {
    side: i32,
    values: Vec<Vec3>,
}

impl Lattice {
    /// `of` each cell's random number.
    fn new((side, seed): (i32, u32), of: impl Fn(Vec3) -> Vec3) -> Self {
        let add = |v: i32, by: u32| (v as u32).wrapping_add(seed.wrapping_mul(by));
        let value = |i: i32| {
            let [x, y, z] = [i % side, i / side % side, i / (side * side)];
            of(unit(hash3([add(x, 1), add(y, 7), add(z, 13)])))
        };
        Self {
            side,
            values: (0..side.pow(3)).map(value).collect(),
        }
    }

    fn at(&self, cell: [i32; 3]) -> Vec3 {
        let [x, y, z] = cell.map(|v| v.rem_euclid(self.side));
        self.values[((z * self.side + y) * self.side + x) as usize]
    }
}

struct Volume {
    slopes: [Lattice; 4],
    points: [Lattice; 2],
    /// The two values of a texel, eight bits each. 0: it is not made.
    texels: Box<[AtomicU16]>,
}

impl Volume {
    fn new() -> Self {
        Self {
            slopes: OCTAVES.map(|octave| Lattice::new(octave, slope)),
            points: CELLS.map(|cells| Lattice::new(cells, |random| random)),
            texels: (0..TEXELS.pow(3)).map(|_| AtomicU16::new(0)).collect(),
        }
    }

    fn texel(&self, id: [i32; 3]) -> [f32; 2] {
        let [x, y, z] = id.map(|v| v.rem_euclid(TEXELS));
        let kept = &self.texels[((z * TEXELS + y) * TEXELS + x) as usize];
        let mut bits = kept.load(Relaxed);
        if bits == 0 {
            // Whoever else makes it makes the same.
            bits = u16::from_le_bytes(self.make([x, y, z]));
            kept.store(bits, Relaxed);
        }
        bits.to_le_bytes().map(|v| f32::from(v) / 255.0)
    }

    /// `weather_kernel`, as eight bits hold it.
    fn make(&self, id: [i32; 3]) -> [u8; 2] {
        let t = Vec3::from_array(id.map(|v| (v as f32 + 0.5) / TEXELS as f32));
        let [wide, narrow] = &self.points;
        let cells = nearest(t, wide) * 0.75 + nearest(t, narrow) * 0.25;
        [self.fractal(t), cells].map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
    }

    fn fractal(&self, t: Vec3) -> f32 {
        let (mut sum, mut total, mut amplitude) = (0.0, 0.0, 0.5);
        for lattice in &self.slopes {
            sum += gradients(t * lattice.side as f32, |cell| lattice.at(cell)) * amplitude;
            total += amplitude;
            amplitude *= 0.5;
        }
        (sum / total * 0.5 + 0.5).clamp(0.0, 1.0)
    }
}

/// How far the nearest point of `lattice` is from `t`, in cells.
fn nearest(t: Vec3, lattice: &Lattice) -> f32 {
    let p = t * lattice.side as f32;
    let f = p - p.floor();
    let nearest = around(p.floor().as_ivec3().to_array())
        .map(|(o, cell)| (o + lattice.at(cell)).distance_squared(f))
        .fold(1e9, f32::min);
    nearest.sqrt().min(1.0)
}

/// Its fractal noise and its cells at `p`, as its texture is sampled there: it
/// repeats, and blends the eight texels round `p`.
pub(crate) fn volume(p: DVec3) -> [f32; 2] {
    let volume = &*VOLUME;
    let texel = (p - p.floor()) * f64::from(TEXELS) - 0.5;
    let first = texel.floor().as_ivec3();
    let [x, y, z] = (texel - texel.floor()).as_vec3().to_array();
    let row = |b: i32, c: i32| {
        let at = |a| volume.texel([first.x + a, first.y + b, first.z + c]);
        let (low, high) = (at(0), at(1));
        [0, 1].map(|i| lerp(low[i], high[i], x))
    };
    let slice = |c: i32| {
        let (low, high) = (row(0, c), row(1, c));
        [0, 1].map(|i| lerp(low[i], high[i], y))
    };
    let (low, high) = (slice(0), slice(1));
    [0, 1].map(|i| lerp(low[i], high[i], z))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shaders_have_the_same_field() {
        let source = include_str!("shaders/clouds_common.wgsl");
        let [a, b, c, d] = FIELD.map(|v| format!("{v:?}"));
        let own = format!("const CLOUD_FIELD: vec4<f32> = vec4<f32>({a}, {b}, {c}, {d});");
        assert!(source.contains(&own), "{own}");
    }

    /// The mean and spread of all its texels.
    #[test]
    fn the_field_is_the_volumes_own() {
        let side = TEXELS as usize;
        let (mut sum, mut square) = ([0.0f64; 2], [0.0f64; 2]);
        let slice = |z: usize| {
            let mut out = ([0.0f64; 2], [0.0f64; 2]);
            for (y, x) in (0..side).flat_map(|y| (0..side).map(move |x| (y, x))) {
                let texel = VOLUME.texel([x as i32, y as i32, z as i32]);
                for c in 0..2 {
                    out.0[c] += f64::from(texel[c]);
                    out.1[c] += f64::from(texel[c]).powi(2);
                }
            }
            out
        };
        let slices: Vec<_> = std::thread::scope(|scope| {
            #[expect(
                clippy::needless_collect,
                reason = "every slice starts before the first is waited for"
            )]
            let tasks: Vec<_> = (0..side).map(|z| scope.spawn(move || slice(z))).collect();
            tasks.into_iter().map(|task| task.join().unwrap()).collect()
        });
        for (one, two) in slices {
            for c in 0..2 {
                sum[c] += one[c];
                square[c] += two[c];
            }
        }
        let count = (side * side * side) as f64;
        let mean = sum.map(|v| v / count);
        let spread = [0, 1].map(|c| (square[c] / count - mean[c] * mean[c]).sqrt());
        let own = [mean[0], spread[0], mean[1], spread[1]];
        let near = |i: usize| (own[i] - f64::from(FIELD[i])).abs() < 1e-4;
        assert!((0..4).all(near), "{own:?} {FIELD:?}");
    }
}
