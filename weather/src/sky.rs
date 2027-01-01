//! What the clouds over a cell are like, from the air in it.

use crate::math::V3;
use crate::physics::{Ground, SUBSTANCES, Substance};
use crate::weather::Weather;

/// The sky over a place.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sky {
    /// The share of it that the clouds of all substances hide, 0 to 1.
    pub cover: f64,
    /// Those of each of the climate's substances.
    pub decks: [Clouds; SUBSTANCES],
    /// 0 clouds with clear lanes between them, 1 clear cells with a ring of
    /// clouds round each: cold air over a warmer sea makes those.
    pub open: f64,
    /// The share that thin ice clouds high over those hide.
    pub high: f64,
    /// K near the ground.
    pub warmth: f64,
    /// How near the air at the ground is to dew, 0 to 1, of the substance that
    /// is nearest to it. 0 where there is no vapour.
    pub damp: f64,
    /// Of that substance, the share that air holds less for each degree that it is
    /// colder, and kg/m³ of mist where the ground has e times too much
    /// ([`at_hour`](crate::at_hour)).
    pub each_degree: f64,
    pub mists: f64,
    /// K by which the hour makes the ground warmer and colder than `warmth`,
    /// which is the mean of a day ([`Day::warmer`](crate::Day::warmer)), and as
    /// much in the gaps of the clouds.
    pub swings: [f64; 2],
    /// Flashes of lightning an hour over each km² of it, in the clouds and to the
    /// ground, as the mean of all of the sky.
    pub flashes: f64,
    /// m/s, in the planet's axes: near the ground, and where high clouds are.
    pub wind: [V3; 2],
}

/// The clouds of one substance.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Clouds {
    /// The share of the sky that they hide, 0 to 1.
    pub cover: f64,
    /// kg/m² in them (mm of water).
    pub amount: f64,
    /// m over the sea.
    pub base: f64,
    pub top: f64,
    /// 0 flat sheets, 1 towers.
    pub form: f64,
    /// How much higher than the lowest the base is, as a share of all the heights
    /// that they have where they are no towers.
    pub lift: f64,
    /// kg/m² an hour that came from the ground into the air.
    pub rises: f64,
    /// kg/m² an hour that fall (mm of rain), and the share of it that is snow.
    pub falls: f64,
    pub snow: f64,
    /// The share of it that falls as showers, from the towers themselves: the rest
    /// falls from sheets, those that towers leave too.
    pub showers: f64,
    /// -1 they dissolve, 1 they grow.
    pub grows: f64,
}

/// Of what falls where all clouds are towers this much falls from the towers, and
/// the rest from the sheets that they leave (Schumacher and Houze 2003).
const FROM_TOWERS: f64 = 0.6;
/// Flashes for each J that air frees as it rises with what falls again: over
/// land and sea alike they are as many as the product of the two (Romps and
/// others 2014).
const FLASHES: f64 = 1.3e-11;
/// K that what rises in a tower is warmer than the air around it where nothing
/// but its own heat drives it, as over a sea.
const RISES_WARMER: f64 = 0.5;

impl Substance {
    /// How full of vapour the air is hides so much of the sky (Sundqvist's: a
    /// coarse cell is not the same everywhere).
    fn hidden(&self, full: f64) -> f64 {
        let left = (1.0 - full.min(1.0)) / (1.0 - self.clouds_from).max(1.0e-3);
        1.0 - left.clamp(0.0, 1.0).sqrt()
    }

    /// What `vapour` and `cloud` of it over `ground` do to the sky.
    fn over(&self, ground: &Ground, colder: f64, vapour: f64, cloud: f64) -> Hides {
        let hidden = 1.0 - (-cloud / self.hides).exp();
        let holds = self.most(ground, colder);
        if holds <= 0.0 {
            return Hides {
                holds,
                full: 0.0,
                hidden,
                cover: hidden,
            };
        }
        let full = (vapour / holds).min(1.0);
        Hides {
            holds,
            full,
            hidden,
            cover: self.hidden(full).max(hidden),
        }
    }
}

/// How a substance hides the sky.
struct Hides {
    /// The most that the air holds, kg/m², and how full of that it is.
    holds: f64,
    full: f64,
    /// The share that its cloud hides where it lies evenly, and as it does.
    hidden: f64,
    cover: f64,
}

impl Weather {
    /// What lies under `cell`.
    pub fn ground(&self, cell: usize) -> &Ground {
        &self.ground[cell]
    }

    /// The share of the sky over `cell` that clouds hide, 0 to 1.
    pub(crate) fn cover(&self, cell: usize) -> f64 {
        let (climate, air, ground) = (&self.climate, &self.air[cell], &self.ground[cell]);
        let colder = climate.colder_at(air.thick[0] + ground.in_the_way());
        let clear = climate.carried().map(|(i, substance)| {
            1.0 - substance
                .over(ground, colder, air.vapour[i], air.cloud[i])
                .cover
        });
        1.0 - clear.product::<f64>()
    }

    /// The sky over the middle of `cell`.
    pub fn sky(&self, cell: usize) -> Sky {
        let (climate, air, ground) = (&self.climate, &self.air[cell], &self.ground[cell]);
        let now = &self.now[cell];
        let colder = climate.colder_at(air.thick[0] + ground.in_the_way());
        // Where the ground is warmer than the air over it, air rises in towers.
        let unstable = 0.065 * (colder - climate.colder_at(self.tops[cell]));
        // How much of its own heat what condenses has to give: 1 on a warm sea.
        let warm = (-0.065 * colder).exp();
        let warmth = self.planet.warmth(colder, ground);

        let mut sky = Sky {
            warmth,
            swings: self.swings(cell),
            open: (0.5 + 1.5 * unstable).clamp(0.0, 1.0),
            wind: [air.wind(0), air.wind(1)],
            ..Sky::default()
        };
        let (mut clear, mut thin) = (1.0, 1.0);
        for (i, substance) in climate.carried() {
            // As a share of what water would do on Earth.
            let scale = substance.hides / 0.1;
            let (falls, grows) = (now.falls[i], now.grows[i]);
            let Hides {
                holds,
                full,
                hidden,
                cover,
            } = substance.over(ground, colder, air.vapour[i], air.cloud[i]);
            let deep = if holds > 0.0 {
                1.0 - (-falls / scale).exp()
            } else {
                0.0
            };
            let form =
                (0.35 + 0.8 * (unstable + 0.065 * self.stirs(cell)) + 0.5 * warm + 0.3 * deep)
                    .clamp(0.0, 1.0);
            let deck = &substance.deck;
            let base = ground.height.max(0.0) + deck.base + deck.dry * (1.0 - full);
            if holds > 0.0 {
                let up = base - ground.height.max(0.0);
                let damp = self.planet.damp_under(up, substance.each_degree);
                if damp > sky.damp {
                    // It gets colder with height, so the air has all that it
                    // holds in so many metres.
                    let up_to = 1.0 / (substance.each_degree * self.planet.lapse()).max(1.0e-9);
                    sky.damp = damp;
                    sky.each_degree = substance.each_degree;
                    sky.mists =
                        self.planet
                            .mists(holds / up_to, substance.each_degree, substance.heat);
                }
            }
            let room = (deck.dry + deck.sheet + deck.heap).max(1.0);
            let top =
                base + deck.sheet + deck.heap * form + deck.tower * deep * warm.min(1.0).sqrt();
            let snow = substance.snows(warmth);
            // Even sheets give drizzle, and heaps that fill their layer only showers.
            let towers = 2.0 * (form - 0.5).max(0.0);
            if substance.heat > 0.0 {
                // Ice that meets drops charges a cloud, so what counts is how much of
                // it is under freezing, over a base that is not.
                let freezes = (warmth - substance.freezes) / self.planet.lapse();
                let tallest = base + deck.sheet + deck.heap + deck.tower * warm.min(1.0).sqrt();
                let icy = (tallest - freezes.max(base)).max(0.0);
                let warmer = RISES_WARMER
                    + self.stirs(cell).max(0.0) * self.planet.rises_by(substance, holds);
                let frees = self.planet.gravity * icy * warmer / warmth.max(1.0);
                sky.flashes += substance.lightning.amount.max(0.0)
                    * (FLASHES * 1.0e6 * falls * towers * (1.0 - snow) * frees);
            }
            sky.decks[i] = Clouds {
                form,
                lift: ((base - deck.base) / room).clamp(0.0, 1.0),
                cover,
                amount: air.cloud[i],
                base,
                top,
                rises: now.rises[i],
                falls,
                showers: FROM_TOWERS * towers,
                snow,
                grows: (grows / (0.3 * scale)).clamp(-1.0, 1.0),
            };
            clear *= 1.0 - cover;
            if holds > 0.0 {
                // They are what towers and fronts leave up there.
                thin *= (-(falls + grows.max(0.0)) / (0.5 * scale)).exp() * (1.0 - 0.3 * hidden);
            }
        }
        // It forms under the open sky.
        sky.mists *= clear;
        sky.cover = 1.0 - clear;
        sky.high = 1.0 - thin;
        sky
    }
}
