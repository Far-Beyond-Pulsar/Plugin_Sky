//! The clouds' weather on the CPU: how much cloud there is over a place, as
//! the passes draw it (`shaders/clouds_common.wgsl`, `cloud_weather_at`,
//! `shaders/cloud_planet_weather.wgsl` and the weather's volume of
//! `shaders/cloud_noise.wgsl`), so a game knows it without asking the GPU, a
//! server included. Everything here is the twin of what has its name there, and
//! `tests/cloud_weather_gpu.rs` holds them together. A place costs about a tenth
//! of a millisecond: it is for the few that a game asks about.

use std::f32::consts::PI;

use glam::{DMat3, DVec3, Mat3, Quat, Vec3};

use crate::weather_map::{Region, WeatherMap};
use crate::AtmosphereRow;

const CLOUD_WEATHER_CONTRAST: f32 = 2.0;
const CLOUD_SHARE_LIMIT: f32 = 2.6;
const CLOUD_REGIME_SPAN: f32 = 0.9;
const CLOUD_MESO_SHARE: f32 = 0.6;
const CLOUD_CELLS_SHARE: f32 = 0.65;
const CLOUD_EDGE: f32 = 0.55;
const CLOUD_MESO_SLOPE: f64 = 0.5;
const CLOUD_GROUPS_SLOPE: f64 = 0.8;
const CLOUD_MESO_WAVES: f64 = 0.23;
const CLOUD_WAVES_LIMIT: f64 = 0.2;
const CLOUD_MESO_RATIO: f64 = std::f64::consts::GOLDEN_RATIO;
const CLOUD_MESO_TURN_A: DMat3 =
    DMat3::from_cols_array(&[0.0, 0.8, 0.6, -0.8, 0.36, -0.48, -0.6, -0.48, 0.64]);
const CLOUD_MESO_TURN_B: DMat3 =
    DMat3::from_cols_array(&[0.64, -0.6, 0.48, 0.48, 0.8, 0.36, -0.6, 0.0, 0.8]);
const CLOUD_TURN: DMat3 = CLOUD_MESO_TURN_B;
const OCTAVE_TURN: Mat3 =
    Mat3::from_cols_array(&[0.0, 0.8, 0.6, -0.8, 0.36, -0.48, -0.6, -0.48, 0.64]);
const SYSTEM_SPACING: f32 = 1.6;
/// The period the planet's weather evolves over (s).
pub const WEATHER_PERIOD_S: f64 = 2_592_000.0;
/// How much faster the wind blows where clouds are than near the ground
/// (`atmosphere_luts.wgsl`).
pub const WIND_ALOFT: f32 = 4.0;
/// Texels along a side of the weather's volume.
const TEXELS: i32 = 64;
/// The mean and spread of the volume's fractal noise, and of its cells.
const FIELD: [f32; 4] = [0.5, 0.0919, 0.5189, 0.1356];

/// Where the wind has carried a sky's clouds, and its planet's weather.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Carried {
    /// World km.
    pub drift: DVec3,
    /// How far through its period the planet's weather is (0..1).
    pub phase: f64,
}

/// The weather over a place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weather {
    /// How likely a cloud is there: 0 a clear sky, 1 clouds without gaps.
    pub cover: f32,
    /// Their form: 0 a flat sheet, 1 heaps that fill the layer.
    pub kind: f32,
}

/// The weather that `sky` has over `up`, a direction from its planet's centre,
/// with the regions that the game simulates, if it does, and how far they are
/// from the map's earlier time to its later one. What a game changed of it is
/// not in it ([`crate::changes::changed`]).
pub fn over(
    sky: &AtmosphereRow,
    carried: &Carried,
    regions: Option<(&WeatherMap, f32)>,
    up: DVec3,
) -> Weather {
    let mean_kind = sky.cloud_type.clamp(0.0, 1.0);
    if sky.clouds_enabled == 0 || sky.cloud_coverage <= 0.0 {
        return Weather {
            cover: 0.0,
            kind: mean_kind,
        };
    }
    let up = up.try_normalize().unwrap_or(DVec3::Y);
    let anchor = up * f64::from(sky.bottom_radius + sky.cloud_bottom);
    let planet = match regions {
        Some((map, later)) => map.at(up, later).into(),
        None => planet_weather(sky, carried.phase, up.as_vec3()),
    };

    let k = 2.0 * planet.open - 1.0;
    let (weight, open) = (CLOUD_CELLS_SHARE * k.abs(), k > 0.0);
    // A mesoscale field's value; of the whole volume its variance too.
    let meso_field = |noise: f32, cells: f32| {
        let cell = if open { cells } else { 1.0 - cells };
        lerp(noise, cell, weight)
    };
    let mesoscale = f64::from(sky.cloud_mesoscale_scale.max(1e-3));
    let radius = anchor.length();
    // How far up or down noise is read along three waves of a `slope`, `long`
    // km from crest to crest, `at` cycles through them (`cloud_wave`).
    let rise = |slope: f64, long: f64, at: DVec3| {
        let highest = (2.0f64 / 3.0).sqrt() / std::f64::consts::TAU * long;
        let waves = (at * std::f64::consts::TAU).map(f64::sin).element_sum();
        up * (slope * highest.min(CLOUD_WAVES_LIMIT * radius) * waves)
    };
    let from = anchor - carried.drift;
    let long = mesoscale / CLOUD_MESO_WAVES;
    let waved = rise(CLOUD_MESO_SLOPE, long, CLOUD_MESO_TURN_B * (anchor / long));
    let meso = (from + waved) / mesoscale;
    let meso_at = CLOUD_MESO_TURN_A * meso;
    let a = volume(meso_at);
    let b = volume(CLOUD_MESO_TURN_B * (meso * CLOUD_MESO_RATIO));
    let groups_at = CLOUD_TURN * (from + rise(CLOUD_GROUPS_SLOPE, mesoscale, meso_at));
    let groups = volume(groups_at / f64::from(sky.cloud_weather_scale.max(1e-3)))[0];

    let across = sky.bottom_radius / sky.cloud_mesoscale_scale.max(1e-3);
    let meso_share = CLOUD_MESO_SHARE * smoothstep(1.0, 4.0, across);
    let groups_share = 1.0 - meso_share;
    let q = meso_share * (0.6 * meso_field(a[0], a[1]) + 0.4 * meso_field(b[0], b[1]))
        + groups_share * groups;
    let [noise_mean, noise_spread, cells_mean, cells_spread] = FIELD;
    let whole = (1.0 - weight).powi(2) * noise_spread.powi(2) + (weight * cells_spread).powi(2);
    let mean = meso_share * meso_field(noise_mean, cells_mean) + groups_share * noise_mean;
    let spread = meso_share.powi(2) * 0.52 * whole + (groups_share * noise_spread).powi(2);
    let sigma = spread.max(1e-8).sqrt();
    let share = (logit(sky.cloud_coverage) + CLOUD_WEATHER_CONTRAST * planet.anomaly)
        .clamp(-CLOUD_SHARE_LIMIT, CLOUD_SHARE_LIMIT);
    let s = CLOUD_EDGE * spread.sqrt();
    let x = 1.6 * (q - mean) / s + (sigma / s) * share;
    Weather {
        cover: 1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp()),
        kind: (mean_kind + (planet.regime - 0.5) * CLOUD_REGIME_SPAN + (groups - noise_mean) * 0.6)
            .clamp(0.0, 1.0),
    }
}

fn logit(p: f32) -> f32 {
    let q = p.clamp(1e-3, 1.0 - 1e-3);
    (q / (1.0 - q)).ln()
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn smoothstep(low: f32, high: f32, x: f32) -> f32 {
    let t = ((x - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ── The weather's volume (`cloud_noise.wgsl`) ───────────────────────────────

/// Its fractal noise and its cells at `p`, as its texture is sampled there: it
/// repeats, and blends the eight texels round `p`.
fn volume(p: DVec3) -> [f32; 2] {
    let texel = (p - p.floor()) * f64::from(TEXELS) - 0.5;
    let first = texel.floor().as_ivec3();
    let [x, y, z] = (texel - texel.floor()).as_vec3().to_array();
    let mut out = [0.0; 2];
    for k in 0..8 {
        let o = [k & 1, (k >> 1) & 1, (k >> 2) & 1];
        let weight = |o: i32, t: f32| if o == 1 { t } else { 1.0 - t };
        let weight = weight(o[0], x) * weight(o[1], y) * weight(o[2], z);
        let at = [first.x + o[0], first.y + o[1], first.z + o[2]];
        let value = volume_texel(at.map(|v| v.rem_euclid(TEXELS)));
        for (out, value) in out.iter_mut().zip(value) {
            *out += weight * value;
        }
    }
    out
}

/// `weather_kernel`, as eight bits hold it.
fn volume_texel(id: [i32; 3]) -> [f32; 2] {
    let t = Vec3::from_array(id.map(|v| (v as f32 + 0.5) / TEXELS as f32));
    let cells = worley(t * 4.0, 4, 23) * 0.75 + worley(t * 8.0, 8, 29) * 0.25;
    [perlin_fbm(t, 4, 4, 11), cells].map(|v| (v.clamp(0.0, 1.0) * 255.0).round() / 255.0)
}

fn lattice_random(cell: [i32; 3], period: i32, seed: u32) -> Vec3 {
    let [x, y, z] = cell.map(|v| v.rem_euclid(period) as u32);
    let add = |v: u32, by: u32| v.wrapping_add(seed.wrapping_mul(by));
    unit(hash3([add(x, 1), add(y, 7), add(z, 13)]))
}

fn perlin(p: Vec3, period: i32, seed: u32) -> f32 {
    gradients(p, |cell| lattice_random(cell, period, seed))
}

/// Gradient noise, about -1..1, from a random number of each lattice cell.
fn gradients(p: Vec3, random: impl Fn([i32; 3]) -> Vec3) -> f32 {
    let i = p.floor().as_ivec3();
    let f = p - p.floor();
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let corner = |k: i32| {
        let o = [k & 1, (k >> 1) & 1, (k >> 2) & 1];
        let g = random([i.x + o[0], i.y + o[1], i.z + o[2]]) * 2.0 - 1.0 + 1e-4;
        g.normalize().dot(f - Vec3::from_array(o.map(|v| v as f32)))
    };
    let edge = |k| lerp(corner(k), corner(k + 1), u.x);
    let face = |k| lerp(edge(k), edge(k + 2), u.y);
    lerp(face(0), face(4), u.z) * 1.6
}

fn worley(p: Vec3, period: i32, seed: u32) -> f32 {
    let i = p.floor().as_ivec3();
    let f = p - p.floor();
    let nearest = around([i.x, i.y, i.z])
        .map(|(o, cell)| (o + lattice_random(cell, period, seed)).distance_squared(f))
        .fold(1e9, f32::min);
    nearest.sqrt().min(1.0)
}

/// A cell and the 26 round it, each with where it is from the first.
fn around(cell: [i32; 3]) -> impl Iterator<Item = (Vec3, [i32; 3])> {
    (0..27).map(move |k| {
        let o = [k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1];
        let at = [cell[0] + o[0], cell[1] + o[1], cell[2] + o[2]];
        (Vec3::from_array(o.map(|v| v as f32)), at)
    })
}

fn perlin_fbm(t: Vec3, cells: i32, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut total, mut amplitude, mut n) = (0.0, 0.0, 0.5, cells);
    for octave in 0..octaves {
        sum += perlin(t * n as f32, n, seed + octave) * amplitude;
        total += amplitude;
        amplitude *= 0.5;
        n *= 2;
    }
    (sum / total * 0.5 + 0.5).clamp(0.0, 1.0)
}

// ── The planet's weather (`cloud_planet_weather.wgsl`) ──────────────────────

struct Planet {
    radius: f32,
    pole: Vec3,
    cell_latitude: f32,
    cells: f32,
    synoptic: f32,
    circulation: f32,
    storminess: f32,
    seed: u32,
    phase: f32,
}

/// What of the map the cover needs: the cirrus is not in it.
#[derive(Clone, Copy)]
struct PlanetWeather {
    anomaly: f32,
    regime: f32,
    open: f32,
}

impl From<Region> for PlanetWeather {
    fn from(region: Region) -> Self {
        Self {
            anomaly: region.anomaly,
            regime: region.regime,
            open: region.open,
        }
    }
}

fn planet_weather(sky: &AtmosphereRow, phase: f64, n: Vec3) -> PlanetWeather {
    let cells = sky.cloud_circulation_cells.round().max(1.0);
    let synoptic = sky.cloud_synoptic_scale.max(1.0);
    let room = smoothstep(1.0, 4.0, sky.bottom_radius / synoptic);
    let w = Planet {
        radius: sky.bottom_radius,
        pole: Vec3::from_array(sky.cloud_pole)
            .try_normalize()
            .unwrap_or(Vec3::Y),
        cell_latitude: 0.5 * PI / cells,
        cells,
        synoptic,
        circulation: sky.cloud_circulation.clamp(0.0, 1.0) * room,
        storminess: sky.cloud_storminess.clamp(0.0, 1.0) * room,
        seed: sky.cloud_seed,
        phase: phase.rem_euclid(1.0) as f32,
    };
    let lat = latitude(&w, n);
    let tropics = 1.0 - smoothstep(0.7, 1.1, lat.abs() / w.cell_latitude);
    let turned = |angle| Quat::from_axis_angle(w.pole, angle) * n;
    let turn = 2.0 * PI * w.phase;
    let weather = weather_at(&w, turned(-turn), 0.0);
    if tropics <= 0.0 {
        return weather;
    }
    let trades = weather_at(&w, turned(turn), tropics);
    PlanetWeather {
        anomaly: lerp(weather.anomaly, trades.anomaly, tropics),
        regime: lerp(weather.regime, trades.regime, tropics),
        open: lerp(weather.open, trades.open, tropics),
    }
}

fn latitude(w: &Planet, n: Vec3) -> f32 {
    n.dot(w.pole).clamp(-1.0, 1.0).asin()
}

fn circulation(w: &Planet, lat: f32) -> f32 {
    (2.0 * w.cells * lat).cos()
}

#[derive(Default)]
struct Systems {
    warped: Vec3,
    pressure: f32,
    cyclone: f32,
    cold: f32,
    eye: f32,
}

fn systems(w: &Planet, n: Vec3) -> Systems {
    let mut out = Systems {
        warped: n,
        ..Systems::default()
    };
    let cell_km = w.synoptic * SYSTEM_SPACING;
    let shell = w.radius / cell_km;
    let base = (n * shell).floor().as_ivec3();
    let east = (w.pole.cross(n) + Vec3::new(1e-6, 0.0, 0.0)).normalize();
    let seed = w.seed.wrapping_mul(7919);
    for (_, cell) in around([base.x, base.y, base.z]) {
        let r0 = random4(cell, seed.wrapping_add(3));
        let centre = Vec3::from_array(cell.map(|v| v as f32)) + Vec3::new(r0[0], r0[1], r0[2]);
        if (centre.length() - shell).abs() > 0.6 {
            continue;
        }
        let at = centre.normalize();
        let distance = w.radius * n.dot(at).clamp(-1.0, 1.0).acos();
        let r1 = random4(cell, seed.wrapping_add(11));
        let lat = latitude(w, at);
        let rising = circulation(w, lat);
        let tropical = lat.abs() < w.cell_latitude * 0.85;
        let low_chance = if tropical {
            0.12 * w.storminess
        } else {
            0.5 + 0.35 * rising
        };
        let low = r0[3] < low_chance;
        let cycles = if low {
            (6.0 + r1[0] * 8.0).floor()
        } else {
            (3.0 + r1[0] * 4.0).floor()
        };
        let life = (PI * fract(cycles * w.phase + r1[1])).sin();
        let mut strength = life * life * (0.55 + 0.45 * r1[2]);
        let mut radius = cell_km * (0.35 + 0.25 * r1[3]);
        let hemisphere = (lat.sin() * 4.0).clamp(-1.0, 1.0);
        let mut spin;
        if low {
            strength *= w.storminess;
            spin = 5.0 * hemisphere;
            if tropical {
                radius *= 0.35;
                spin *= 1.6;
                strength = (strength * 1.8).min(1.0);
            }
        } else {
            strength *= w.storminess.max(w.circulation);
            spin = -1.5 * hemisphere;
        }
        let x = distance / radius;
        let core = (-x * x).exp();
        if core > 1e-3 {
            out.warped = Quat::from_axis_angle(at, spin * strength * core) * out.warped;
        }
        let reach = (-x * x * 0.5).exp();
        if low {
            out.pressure -= strength * reach;
            let near = strength * (-x * x * 0.25).exp();
            out.cyclone += near;
            let away = n - at;
            let west = -away.dot(east) * shell;
            let side = at.dot(w.pole);
            let side = if side == 0.0 { 0.0 } else { side.signum() };
            let equatorward = -away.dot(w.pole) * side * shell;
            out.cold += near * smoothstep(0.0, 0.6, west + 0.5 * equatorward);
            if tropical {
                out.eye = out.eye.max(strength * (-x * x * 60.0).exp());
            }
        } else {
            out.pressure += strength * reach * 0.8;
        }
    }
    out
}

fn weather_at(w: &Planet, n: Vec3, tropics: f32) -> PlanetWeather {
    let s = systems(w, n);
    let shell = w.radius / w.synoptic;
    let noise = |scale: f32, octaves, seed: u32| fbm(n * scale, octaves, w.seed.wrapping_add(seed));
    let lat = latitude(w, n);
    let meander = noise(shell * 0.4, 2, 501) * w.cell_latitude * 0.15;
    let band = circulation(w, lat + meander) * w.circulation;
    let last = w.cell_latitude * (w.cells - 1.0);
    let polar = smoothstep(last, w.cell_latitude * w.cells, lat.abs()) * w.circulation;
    let ridge = 1.0 - gradient_noise(s.warped * (shell * 1.4), w.seed.wrapping_add(601)).abs();
    let fronts = ridge.powi(4) * (s.cyclone * 1.5).clamp(0.0, 1.0);
    let synoptic = fbm(s.warped * shell, 4, w.seed.wrapping_add(701));
    let regional = noise(shell * 3.0, 3, 801);
    let local = noise(shell * 8.0, 2, 851);
    let decks = smoothstep(0.05, 0.35, noise(shell * 0.7, 3, 901))
        * (-band).clamp(0.0, 1.0)
        * (1.0 - tropics)
        + polar * 0.6;
    let convergence = band.clamp(0.0, 1.0) * tropics;
    let variety =
        (0.45 * synoptic + 0.45 * regional + 0.3 * local) * w.storminess.max(0.5 * w.circulation);
    let anomaly =
        0.55 * band * (1.0 - polar * 0.5) + 0.6 * decks - 0.9 * s.pressure + 1.1 * fronts + variety
            - 3.0 * s.eye;
    let stratiform = (fronts * 1.6 + (-s.pressure).clamp(0.0, 1.0) * 0.6)
        .max(decks)
        .clamp(0.0, 1.0);
    let convective = (convergence + s.cold * 0.8 + variety.clamp(0.0, 1.0) * 0.3).clamp(0.0, 1.0);
    PlanetWeather {
        anomaly,
        regime: (0.5 + 0.5 * convective - 0.5 * stratiform).clamp(0.0, 1.0),
        open: (0.5 + 0.7 * s.cold + 0.4 * convergence - 0.7 * decks
            + 0.3 * regional * w.storminess)
            .clamp(0.0, 1.0),
    }
}

pub(crate) fn gradient_noise(p: Vec3, seed: u32) -> f32 {
    gradients(p, |cell| {
        let [x, y, z, _] = random4(cell, seed);
        Vec3::new(x, y, z)
    })
}

pub(crate) fn fbm(p: Vec3, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut total, mut amplitude, mut q) = (0.0, 0.0, 0.5, p);
    for octave in 0..octaves {
        sum += gradient_noise(q, seed.wrapping_add(octave * 101)) * amplitude;
        total += amplitude;
        amplitude *= 0.5;
        q = OCTAVE_TURN * q * 2.0;
    }
    sum / total
}

fn fract(x: f32) -> f32 {
    x - x.floor()
}

// ── The frame's hash (`helio_frame_api::sampling`), which a server is without ─

/// Its top 24 bits as numbers in 0..1.
fn unit(v: [u32; 3]) -> Vec3 {
    Vec3::from_array(v.map(|v| (v >> 8) as f32 / 16_777_216.0))
}

fn random4(cell: [i32; 3], seed: u32) -> [f32; 4] {
    let [x, y, z] = cell.map(|v| v as u32);
    hash4([x, y, z, seed]).map(|v| (v >> 8) as f32 / 16_777_216.0)
}

fn step(v: u32) -> u32 {
    v.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
}

fn mix(v: &mut u32, a: u32, b: u32) {
    *v = v.wrapping_add(a.wrapping_mul(b));
}

fn hash3(input: [u32; 3]) -> [u32; 3] {
    let [mut x, mut y, mut z] = input.map(step);
    for again in [false, true] {
        if again {
            [x, y, z] = [x, y, z].map(|v| v ^ (v >> 16));
        }
        mix(&mut x, y, z);
        mix(&mut y, z, x);
        mix(&mut z, x, y);
    }
    [x, y, z]
}

fn hash4(input: [u32; 4]) -> [u32; 4] {
    let [mut x, mut y, mut z, mut w] = input.map(step);
    for again in [false, true] {
        if again {
            [x, y, z, w] = [x, y, z, w].map(|v| v ^ (v >> 16));
        }
        mix(&mut x, y, w);
        mix(&mut y, z, x);
        mix(&mut z, x, y);
        mix(&mut w, y, z);
    }
    [x, y, z, w]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "gpu")]
    #[test]
    fn the_hash_is_the_frames() {
        use helio_frame_api::sampling;
        for v in [[0, 0, 0, 0], [1, 2, 3, 4], [u32::MAX, 7, 1 << 31, 99]] {
            assert_eq!(hash4(v), sampling::hash4(v));
            let [x, y, z, _] = v;
            assert_eq!(hash3([x, y, z]), sampling::hash3([x, y, z]));
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn the_shaders_have_the_same_wind_aloft() {
        let source = include_str!("shaders/atmosphere_luts.wgsl");
        assert!(source.contains(&format!("const WIND_ALOFT: f32 = {WIND_ALOFT:.1};")));
    }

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
                let texel = volume_texel([x as i32, y as i32, z as i32]);
                for c in 0..2 {
                    out.0[c] += f64::from(texel[c]);
                    out.1[c] += f64::from(texel[c]).powi(2);
                }
            }
            out
        };
        let slices: Vec<_> = std::thread::scope(|scope| {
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

    /// Over a whole planet the clouds cover about the share of the sky that they
    /// were asked to, more where it rises, and the wind takes them along.
    #[test]
    fn the_weather_covers_the_sky_it_is_asked_to() {
        let mut layer = crate::CloudLayer::cumulus();
        layer.weather = crate::PlanetWeather::calm();
        layer.coverage = 0.45;
        let sky = AtmosphereRow::earth().with_clouds(layer);
        let still = Carried::default();
        let ups: Vec<DVec3> = (0..400)
            .map(|i| {
                let (z, a) = ((f64::from(i) + 0.5) / 200.0 - 1.0, f64::from(i) * 2.399_963);
                let s = (1.0 - z * z).sqrt();
                DVec3::new(s * a.cos(), z, s * a.sin())
            })
            .collect();
        let mean = ups
            .iter()
            .map(|up| over(&sky, &still, None, *up).cover)
            .sum::<f32>()
            / ups.len() as f32;
        assert!((mean - 0.45).abs() < 0.05, "{mean}");

        // 12 km on, the same cloud.
        let blown = Carried {
            drift: DVec3::new(12.0, 0.0, 0.0),
            phase: 0.0,
        };
        let radius = f64::from(sky.bottom_radius + sky.cloud_bottom);
        let there = DVec3::new(12.0, radius, 0.0);
        let (was, is) = (
            over(&sky, &still, None, DVec3::Y),
            over(&sky, &blown, None, there),
        );
        // The ground falls 11 m in that far.
        assert!((was.cover - is.cover).abs() < 0.02, "{was:?} {is:?}");
        let far = over(&sky, &still, None, there);
        assert!((far.cover - was.cover).abs() > 1e-4, "{far:?}");
    }

    #[test]
    fn a_sky_without_clouds_has_no_weather() {
        let sky = AtmosphereRow::earth();
        assert_eq!(over(&sky, &Carried::default(), None, DVec3::Y).cover, 0.0);
    }
}
