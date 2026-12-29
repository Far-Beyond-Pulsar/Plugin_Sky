//! What the clouds over a cell are like, from the air in it.

use crate::math::{V3, dot};
use crate::physics::{Climate, Now, holds};
use crate::weather::Weather;

/// The sky over a place.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sky {
    /// The share of it that clouds hide, 0 to 1.
    pub cover: f64,
    /// mm of water in them.
    pub water: f64,
    /// 0 flat sheets, 1 towers.
    pub form: f64,
    /// 0 clouds with clear lanes between them, 1 clear cells with a ring of
    /// clouds round each: cold air over a warmer sea makes those.
    pub open: f64,
    /// m over the sea.
    pub base: f64,
    pub top: f64,
    /// The share that thin ice clouds high over those hide.
    pub high: f64,
    /// mm an hour.
    pub rain: f64,
    /// -1 they dissolve, 1 they grow.
    pub grows: f64,
    /// m/s, in the planet's axes: near the ground, and where high clouds are.
    pub wind: [V3; 2],
}

/// How full of vapour the air is hides so much of the sky (Sundqvist's: a
/// coarse cell is not the same everywhere).
fn hidden(climate: &Climate, full: f64) -> f64 {
    let left = (1.0 - full.min(1.0)) / (1.0 - climate.clouds_from);
    1.0 - left.clamp(0.0, 1.0).sqrt()
}

impl Weather {
    /// The sky over the middle of `cell`.
    pub fn sky(&self, cell: usize) -> Sky {
        let (climate, air, ground) = (&self.climate, &self.air[cell], &self.ground[cell]);
        let Now { rain, grows } = self.now[cell];
        let top = air.thick[0] + ground.in_the_way();
        let most = holds(climate, ground, top);
        let full = (air.vapour / most).min(1.0);
        // Where the ground is warmer than the air over it, air rises in towers.
        let sine = dot(self.planet.axis, self.grid.up[cell]);
        let below = holds(climate, ground, climate.top_at(sine));
        let unstable = (below / most).ln();
        let warm = most / climate.holds;
        let deep = 1.0 - (-rain / 1.0).exp();
        // As dry as the air is, so high a cloud begins.
        let base = ground.height.max(0.0) + 300.0 + 2500.0 * (1.0 - full);
        let form = (0.35 + 0.8 * unstable + 0.5 * warm + 0.3 * deep).clamp(0.0, 1.0);
        let thin = 1.0 - (-air.cloud / 0.1).exp();
        Sky {
            cover: hidden(climate, full).max(thin),
            water: air.cloud,
            form,
            open: (0.5 + 1.5 * unstable).clamp(0.0, 1.0),
            base,
            top: base + 300.0 + 1700.0 * form + 7000.0 * deep * warm.min(1.0).sqrt(),
            // They are what towers and fronts leave up there.
            high: 1.0 - (-(rain + grows.max(0.0)) / 0.5).exp() * (1.0 - 0.3 * thin),
            rain,
            grows: (grows / 0.3).clamp(-1.0, 1.0),
            wind: [air.wind(0), air.wind(1)],
        }
    }
}
