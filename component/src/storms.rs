//! The storms of the simulated weather: single towers of cloud, some km wide,
//! each with a heavy shower under it and maybe lightning in it.
//!
//! The weather says how much of a wide country's rain falls from towers and how
//! often there is lightning. Here storms do it: there is room for one beside
//! the other over the whole planet, the wind carries them as it does the clouds,
//! and each lives for less than an hour. What a storm does follows from its
//! place, its number, the weather's seed and its clock. So nothing is kept, and
//! all players have the same storms.

use std::f64::consts::PI;

use glam::{DVec3, I64Vec3};
use pulsar_scenedb::World;
use weather_sim::Dice;

use crate::clouds::{Change, CloudsInPlay, Sky};

/// There is room for one storm in each cube of so many metres that the ground goes
/// through, where its place in the cube is near enough to the ground.
const APART: f64 = 24_000.0;
/// How far from the ground, up and down, a storm's place in its cube may be.
const NEAR: f64 = 0.25 * APART;
/// So there is room for one in each of so many km².
pub(crate) const EACH_KM2: f64 = APART * APART * APART / (2.0 * NEAR) * 1.0e-6;
/// Seconds that one lives.
const LIVES: f64 = 2_400.0;
/// A planet of a smaller radius than so many times [`APART`] has smaller storms.
const FEWEST: f64 = 4.0;
/// How far from its middle a storm's shower reaches, m: less towards there.
const SHOWER: f64 = 9_000.0;
/// mm an hour in the middle of one, as the mean of its life.
const HEAVY: f64 = 20.0;
/// mm an hour that a country has under storms side by side.
const FULL: f64 = HEAVY * whole_km2(SHOWER) / EACH_KM2;
/// A storm is all there where the country's rain is this share over what it takes,
/// and not yet where it is so much under it.
const EDGE: f64 = 0.25;
/// How far its cloud reaches, m.
const TOWER: f64 = 12_000.0;

/// What reaches so far from its middle is as much there as so many km² of it
/// without an edge ([`inside`]).
const fn whole_km2(reach: f64) -> f64 {
    PI * reach * reach / 3.0 * 1.0e-6
}

/// How much of a shower or a tower there is so far from its middle, as a share of
/// its reach. The clouds' changes have the same edge.
fn inside(share: f64) -> f64 {
    (1.0 - share * share).max(0.0).powi(2)
}

/// Dice for what the numbers `of` say.
pub(crate) fn dice(seed: u64, of: &[i64]) -> Dice {
    let mut dice = Dice(seed);
    for number in of {
        let next = (dice.roll() * (1u64 << 53) as f64) as u64;
        dice = Dice(next ^ (*number as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    }
    dice
}

/// Where there can be a storm at some moment, and how strong it would be.
pub(crate) struct Storm {
    pub cube: I64Vec3,
    /// Which of those in the cube, one after the other.
    pub number: i64,
    /// From the planet's centre.
    pub up: DVec3,
    /// It is there where the weather has about more than this of what storms side by
    /// side would, 0 to 1 ([`EDGE`]).
    chance: f64,
    /// How strong it is now, where 1 is the mean of all.
    strong: f64,
}

impl Storm {
    /// How strong it is where the country round it has so many times what storms
    /// side by side would: most such storms are not there where that is little.
    pub fn of(&self, country: f64) -> f64 {
        // It grows as the country's rain does, and does not stand there at once.
        let most = country * (1.0 + EDGE);
        if self.chance >= most {
            return 0.0;
        }
        let there = ((most - self.chance) / (2.0 * EDGE * country)).min(1.0);
        // The mean of `there` over all chances, so that the country has its rain.
        let past = (most - 1.0).max(0.0);
        let mean = if country * (1.0 - EDGE) < 1.0 {
            country - past * past / (4.0 * EDGE * country)
        } else {
            1.0
        };
        self.strong * there * country / mean
    }
}

/// The places for storms round a planet.
pub(crate) struct Places {
    /// m.
    pub radius: f64,
    /// How much smaller than Earth's its storms are.
    pub smaller: f64,
    pub seed: u64,
    /// How far the wind has carried them, m.
    pub drift: DVec3,
}

impl Places {
    pub fn new(radius: f64, seed: u64, drift: DVec3) -> Self {
        Self {
            radius,
            smaller: (radius / (FEWEST * APART)).min(1.0),
            seed,
            drift,
        }
    }

    /// The storm of the `cube` at the time `clock`, s. None if none is there.
    fn storm(&self, cube: I64Vec3, clock: f64) -> Option<Storm> {
        let (apart, near) = (APART * self.smaller, NEAR * self.smaller);
        // Most cubes are all in the sky or in the ground.
        let middle = ((cube.as_dvec3() + 0.5) * apart + self.drift).length();
        let corner = 0.5 * 3.0f64.sqrt() * apart;
        if (middle - self.radius).abs() > corner + near {
            return None;
        }
        let mut place = dice(self.seed, &cube.to_array());
        // Not all begin at once.
        let lived = clock / LIVES + place.roll();
        let number = lived.floor();
        let mut storm = dice(self.seed, &[cube.x, cube.y, cube.z, number as i64]);
        let in_cube = DVec3::from_array(std::array::from_fn(|_| storm.roll()));
        let at = (cube.as_dvec3() + in_cube) * apart + self.drift;
        let far = at.length();
        // The wind blows straight on over a round planet, so it carries a storm's
        // place up or down too: it is weaker there, and not gone at once.
        let off = (far - self.radius) / near;
        let there = 1.5 * (1.0 - off * off);
        if there <= 0.0 {
            return None;
        }
        let age = (PI * (lived - number)).sin();
        Some(Storm {
            cube,
            number: number as i64,
            up: at / far,
            chance: storm.roll(),
            strong: 2.0 * age * age * there,
        })
    }

    /// The storms whose middle is up to `reach` metres from `at` (from the planet's
    /// centre) on the ground, at the time `clock`.
    pub fn storms(&self, at: DVec3, reach: f64, clock: f64) -> impl Iterator<Item = Storm> {
        let apart = APART * self.smaller;
        let on_ground = at.normalize_or(DVec3::Y) * self.radius;
        // A storm's place is not on the ground.
        let around = reach + NEAR * self.smaller;
        let middle = on_ground - self.drift;
        let [from, to] = [-around, around].map(|by| ((middle + by) / apart).floor().as_i64vec3());
        let cubes = (from.x..=to.x).flat_map(move |x| {
            (from.y..=to.y).flat_map(move |y| (from.z..=to.z).map(move |z| I64Vec3::new(x, y, z)))
        });
        cubes
            .filter_map(move |cube| self.storm(cube, clock))
            .filter(move |storm| (storm.up * self.radius).distance(on_ground) <= reach)
    }

    /// What storms rain on the place towards `up` at the time `clock`, in mm an
    /// hour, where they bring as much to a wide country as `country` says of a
    /// direction.
    fn rain(&self, up: DVec3, clock: f64, country: impl Fn(DVec3) -> f64) -> f64 {
        let reach = SHOWER * self.smaller;
        let of = |storm: Storm| {
            let away = up.distance(storm.up) * self.radius / reach;
            HEAVY * inside(away) * storm.of(country(storm.up) / FULL)
        };
        self.storms(up, reach, clock).map(of).sum()
    }
}

/// The storms of one sky at this moment.
pub(crate) struct Storms<'a> {
    pub sky: &'a Sky,
    clouds: &'a CloudsInPlay,
    /// Seconds of the game since its weather began.
    pub clock: f64,
    pub places: Places,
}

impl<'a> Storms<'a> {
    /// Those of `sky`, if its weather is simulated and a game is played.
    pub fn of(sky: &'a Sky, clouds: &'a CloudsInPlay) -> Option<Self> {
        let weather = sky.weather.as_ref()?;
        let radius = f64::from(sky.row.bottom_radius) * 1000.0;
        Some(Self {
            clock: weather.clock()?,
            places: Places::new(radius, weather.seed(), clouds.carried.drift * 1000.0),
            clouds,
            sky,
        })
    }

    pub fn over(world: &'a World, sky: &'a Sky) -> Option<Self> {
        Self::of(sky, world.get::<CloudsInPlay>(sky.instance)?)
    }

    /// Flashes a second for each km² of the country towards `up` from the planet's
    /// centre.
    pub fn flashes(&self, up: DVec3) -> f64 {
        let weather = self.sky.weather.as_ref();
        weather.map_or(0.0, |weather| weather.flashes(up) / 3600.0)
    }

    /// mm an hour that storms bring to the country towards `up`.
    fn showers(&self, up: DVec3) -> f64 {
        let weather = self.sky.weather.as_ref();
        weather.map_or(0.0, |weather| weather.showers(up))
    }

    /// How strong the shower of `storm` is, where 1 is the usual one.
    fn shower(&self, storm: &Storm) -> f64 {
        storm.of(self.showers(storm.up) / FULL)
    }

    /// The share of the clouds that the game left towards `up`.
    pub fn left(&self, up: DVec3) -> f64 {
        self.sky
            .changed(1.0, self.clouds.changes.iter(), up * self.sky.shell())
    }

    /// What rains on the place towards `up` from storms, in mm an hour.
    pub fn rain(&self, up: DVec3) -> f64 {
        let rains = self.places.rain(up, self.clock, |up| self.showers(up));
        // It falls out of the cloud.
        if rains > 0.0 {
            rains * self.left(up)
        } else {
            0.0
        }
    }

    /// The storms' clouds that reach within `reach` metres of the place towards
    /// `up`: each fills a round piece of the sky up to the top.
    pub fn towers(&self, up: DVec3, reach: f64) -> Vec<Change> {
        let wide = TOWER * self.places.smaller;
        self.places
            .storms(up, reach + wide, self.clock)
            .filter_map(|storm| {
                let strong =
                    self.shower(&storm)
                        .max(storm.of(crate::lightning::storms_side_by_side(
                            self.flashes(storm.up),
                        )));
                // One that rains hard hides all of the sky.
                let amount = 1.0 - (-2.0 * strong).exp();
                (amount > 0.01).then(|| Change {
                    at: storm.up * self.sky.shell(),
                    radius: wide * 0.001,
                    amount,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EARTH: f64 = 6.36e6;

    /// What rains at places all over a square country round `up`, mm an hour.
    fn rains(places: &Places, up: DVec3, clock: f64, country: f64) -> Vec<f64> {
        let (right, front) = up.any_orthonormal_pair();
        (0..10_000)
            .map(|i| {
                let [x, y] = [i % 100, i / 100].map(|i| (f64::from(i) - 49.5) * 5_000.0);
                let at = (up * places.radius + right * x + front * y).normalize();
                places.rain(at, clock, |_| country)
            })
            .collect()
    }

    /// Storms bring a country what its weather has for it, wherever on the planet it
    /// is and however far the wind has carried them, but to few places at once.
    #[test]
    fn storms_bring_a_country_its_rain() {
        for country in [0.1, 0.4, 3.0] {
            let mut all = Vec::new();
            for seed in 0..8 {
                let up = DVec3::new(0.3, seed as f64 - 4.0, 0.5).normalize();
                let drift = DVec3::new(4.0e5, 1.0e5, -2.0e6) * seed as f64;
                let places = Places::new(EARTH, seed, drift);
                all.extend(rains(&places, up, 1.0e4, country));
            }
            let mean = all.iter().sum::<f64>() / all.len() as f64;
            // The first is what some 100 storms bring, each of its own strength.
            assert!((mean / country - 1.0).abs() < 0.25, "{mean} of {country}");
            let dry = all.iter().filter(|rain| **rain == 0.0).count();
            let share = dry as f64 / all.len() as f64;
            let most = all.iter().fold(0.0f64, |most, rain| most.max(*rain));
            println!("{country} mm/h: {share} dry, {most} at most");
            assert!(country > 0.2 || share > 0.8, "{share} dry");
            assert!(most > 25.0, "{most} at most");
        }
    }

    /// A storm comes as the country's rain grows, and never stands there at once.
    #[test]
    fn a_storm_grows_with_the_rain_of_its_country() {
        let storm = |chance| Storm {
            cube: I64Vec3::ZERO,
            number: 0,
            up: DVec3::Y,
            chance,
            strong: 1.0,
        };
        let countries = || (0..4_000).map(|i| f64::from(i) * 0.001);
        for chance in [0.05, 0.3, 0.7, 0.99] {
            let strong: Vec<f64> = countries().map(|c| storm(chance).of(c)).collect();
            for (at, two) in strong.windows(2).enumerate() {
                let grows = 0.001 * (1.5 + (1.0 + EDGE).powi(2) / (2.0 * EDGE * chance));
                assert!((two[1] - two[0]).abs() < grows, "{chance} at {at}: {two:?}");
            }
        }
        // All chances together give the country its rain.
        for country in [0.1, 0.5, 0.79, 0.9, 1.0, 1.2, 1.32, 1.34, 3.0] {
            let all = (0..10_000).map(|i| storm((f64::from(i) + 0.5) * 1.0e-4).of(country));
            let mean = all.sum::<f64>() * 1.0e-4;
            assert!((mean / country - 1.0).abs() < 1.0e-3, "{mean} of {country}");
        }
    }

    /// The wind carries them along the ground.
    #[test]
    fn the_wind_carries_a_storm() {
        let up = DVec3::Y;
        let rain = |drift: f64, at: f64| {
            let places = Places::new(EARTH, 5, DVec3::X * drift);
            let at = DVec3::new(at, EARTH, 0.0).normalize();
            places.rain(at, 3.0e4, |_| 1.0)
        };
        let wet = (-40..40).map(|i| f64::from(i) * 2_000.0);
        let wet = wet.max_by(|a, b| rain(0.0, *a).total_cmp(&rain(0.0, *b)));
        let wet = wet.unwrap();
        let (here, there) = (rain(0.0, wet), rain(5_000.0, wet + 5_000.0));
        assert!(here > 5.0, "{here}");
        assert!((there / here - 1.0).abs() < 0.1, "{here}, then {there}");
        assert!(
            rains(&Places::new(EARTH, 5, DVec3::ZERO), up, 0.0, 0.0)
                .iter()
                .all(|rain| *rain == 0.0)
        );
    }

    /// A shower comes, and goes within the hour.
    #[test]
    fn a_storm_lives_for_less_than_an_hour() {
        let places = Places::new(EARTH, 9, DVec3::ZERO);
        let rain = |minute: i32| places.rain(DVec3::Y, f64::from(minute) * 60.0, |_| 1.0);
        let wet: Vec<bool> = (0..6_000).map(|minute| rain(minute) > 0.5).collect();
        let longest = wet.split(|wet| !wet).map(<[bool]>::len).max().unwrap_or(0);
        let share = wet.iter().filter(|wet| **wet).count() as f64 / wet.len() as f64;
        println!("wet {share} of the time, {longest} minutes at most");
        // Two may come right after each other.
        assert!(longest > 15 && longest < 100, "{longest} minutes");
    }
}
