//! What a game says of its clouds, for the passes that draw them
//! (`shaders/cloud_changes.wgsl`): where the wind had carried them at some
//! time, and what it took from them or added since.

use bytemuck::{Pod, Zeroable};

/// How many changes of a sky's clouds there are at most
/// (`MOST_CLOUD_CHANGES` in `shaders/sky_layers.wgsl`): with the sky's word
/// they are 48 rows, one stored field of them.
pub const MOST: usize = 47;

/// [`CloudStateRow::tall`] of a hole at its own height, and of one that goes on to
/// the next row's as a tube.
pub const HOLE: f32 = -1.0;
pub const HOLE_GOES_ON: f32 = -2.0;

/// One row: a sky's own word, or one change of its clouds. A zeroed one is
/// neither.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CloudStateRow {
    /// The word: how far the wind had carried the clouds (km). A change: its
    /// middle at that time, from the planet's centre (km).
    pub at: [f32; 3],
    /// A change's radius (km). The word: how far the weather that the game
    /// simulates is from its map's earlier time to the later one (0 to 1).
    pub radius: f32,
    /// A change: how much of the clouds in its middle is gone (down to -1),
    /// or how much of the clear sky there they fill (up to 1); less towards
    /// its edge. The word: where the planet's weather was in its period.
    pub amount: f32,
    /// One-based row of the atmosphere whose clouds they are (0: nothing).
    pub sky: u32,
    /// The word: which one it is, never 0. A new one puts the clouds there; in
    /// between, the frame's clock carries them on. A change: 0.
    pub epoch: u32,
    /// A change: a tower of cloud, which fills so much of the clear sky in its
    /// middle and all heights of the layer. What the game took is taken from it
    /// too. [`HOLE`] and [`HOLE_GOES_ON`]: no change of all heights but a hole,
    /// round where it is.
    pub tall: f32,
}

// SAFETY: a `#[repr(C)]` bytemuck `Pod` row: no padding bytes, any bit
// pattern valid.
unsafe impl pulsar_scenedb::Pod for CloudStateRow {}

/// All a game says of one sky's clouds: its word, then their changes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CloudState(pub [CloudStateRow; 1 + MOST]);

impl CloudState {
    pub const ROWS: u32 = 1 + MOST as u32;
}

/// `cover`, the weather's at a place, less what `changes` took from it and
/// with what they added: `cloud_changed` in `shaders/clouds_common.wgsl`. Each
/// is how far the place is from a change's middle, as a share of its radius,
/// and the change's amount.
pub fn changed(cover: f32, changes: impl Iterator<Item = (f32, f32)>) -> f32 {
    let (mut left, mut clear) = (1.0, 1.0);
    for (away, amount) in changes {
        let inside = (1.0 - away * away).max(0.0);
        let amount = amount * inside * inside;
        left *= 1.0 + amount.min(0.0);
        clear *= 1.0 - amount.max(0.0);
    }
    1.0 - (1.0 - cover * left) * clear
}

/// How much of the cover a hole in the clouds leaves at a place: `cloud_holes_leave`
/// in `shaders/clouds_common.wgsl`, where a point is seen as one. `away` is how far
/// it is from the hole's middle as a share of its radius: all of `amount` is gone
/// to 0.7 of it.
pub fn hole(away: f32, amount: f32) -> f32 {
    let inside = (2.0 * (1.0 - away * away)).clamp(0.0, 1.0);
    1.0 + amount.min(0.0) * inside * inside * (3.0 - 2.0 * inside)
}

/// How much of the sky towers fill at a place (0 to 1), and how near to the tallest
/// the clouds are there. Each is how far the place is from its middle, as a share of
/// its radius, and its amount.
pub fn raised(towers: impl Iterator<Item = (f32, f32)>) -> f32 {
    1.0 - towers.fold(1.0, |clear, (away, amount)| {
        let inside = (1.0 - away * away).max(0.0);
        clear * (1.0 - amount * inside * inside)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_leaves_a_share_of_the_clouds_and_of_the_clear_sky() {
        let at = |cover, changes: &[(f32, f32)]| changed(cover, changes.iter().copied());
        assert_eq!(at(0.6, &[]), 0.6);
        assert_eq!(at(0.6, &[(1.0, -1.0), (3.0, 1.0)]), 0.6, "outside both");
        assert!(at(0.6, &[(0.0, -1.0)]).abs() < 1e-6, "all of it is gone");
        assert!((at(0.6, &[(0.0, -0.5)]) - 0.3).abs() < 1e-6);
        assert!(
            (at(0.0, &[(0.0, 1.0)]) - 1.0).abs() < 1e-6,
            "a clear sky fills"
        );
        let both = [(0.2, -0.7), (0.5, 0.4)];
        let turned = [both[1], both[0]];
        assert!(
            (at(0.5, &both) - at(0.5, &turned)).abs() < 1e-6,
            "in any order"
        );
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn the_shaders_know_how_many_changes_there_are() {
        let source = include_str!("shaders/sky_layers.wgsl");
        assert!(source.contains(&format!("MOST_CLOUD_CHANGES: u32 = {MOST}u;")));
    }
}
