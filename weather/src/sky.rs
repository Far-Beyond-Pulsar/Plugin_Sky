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
    /// 0 flat sheets, 1 towers.
    pub form: f64,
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
    /// kg/m² an hour that came from the ground into the air.
    pub rises: f64,
    /// kg/m² an hour that fall (mm of rain), and the share of it that is snow.
    pub falls: f64,
    pub snow: f64,
    /// -1 they dissolve, 1 they grow.
    pub grows: f64,
}

impl Substance {
    /// How full of vapour the air is hides so much of the sky (Sundqvist's: a
    /// coarse cell is not the same everywhere).
    fn hidden(&self, full: f64) -> f64 {
        let left = (1.0 - full.min(1.0)) / (1.0 - self.clouds_from).max(1.0e-3);
        1.0 - left.clamp(0.0, 1.0).sqrt()
    }
}

impl Weather {
    /// What lies under `cell`.
    pub fn ground(&self, cell: usize) -> &Ground {
        &self.ground[cell]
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
            open: (0.5 + 1.5 * unstable).clamp(0.0, 1.0),
            wind: [air.wind(0), air.wind(1)],
            ..Sky::default()
        };
        let (mut clear, mut most, mut thin) = (1.0, 0.0, 1.0);
        for (i, substance) in climate.carried() {
            // As a share of what water would do on Earth.
            let scale = substance.hides / 0.1;
            let (falls, grows) = (now.falls[i], now.grows[i]);
            let hidden = 1.0 - (-air.cloud[i] / substance.hides).exp();
            let holds = substance.most(ground, colder);
            let full = if holds > 0.0 {
                (air.vapour[i] / holds).min(1.0)
            } else {
                0.0
            };
            let deep = if holds > 0.0 {
                1.0 - (-falls / scale).exp()
            } else {
                0.0
            };
            let form = (0.35 + 0.8 * unstable + 0.5 * warm + 0.3 * deep).clamp(0.0, 1.0);
            let cover = if holds > 0.0 {
                substance.hidden(full).max(hidden)
            } else {
                hidden
            };
            let deck = &substance.deck;
            let base = ground.height.max(0.0) + deck.base + deck.dry * (1.0 - full);
            if holds > 0.0 {
                let up = base - ground.height.max(0.0);
                let damp = self.planet.damp_under(up, substance.each_degree);
                sky.damp = sky.damp.max(damp);
            }
            sky.decks[i] = Clouds {
                cover,
                amount: air.cloud[i],
                base,
                top: base
                    + deck.sheet
                    + deck.heap * form
                    + deck.tower * deep * warm.min(1.0).sqrt(),
                rises: now.rises[i],
                falls,
                snow: substance.snows(warmth),
                grows: (grows / (0.3 * scale)).clamp(-1.0, 1.0),
            };
            clear *= 1.0 - cover;
            // The form is that of what hides most of it.
            if cover >= most {
                (most, sky.form) = (cover, form);
            }
            if holds > 0.0 {
                // They are what towers and fronts leave up there.
                thin *= (-(falls + grows.max(0.0)) / (0.5 * scale)).exp() * (1.0 - 0.3 * hidden);
            }
        }
        sky.cover = 1.0 - clear;
        sky.high = 1.0 - thin;
        sky
    }
}
