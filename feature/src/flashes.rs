//! Lightning for the passes that draw it (`shaders/atmosphere_composite.wgsl`).

use bytemuck::{Pod, Zeroable};

/// How many flashes of a sky are drawn at once at most.
pub const MOST: usize = 8;

/// One flash. A zeroed one is none.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FlashRow {
    /// Its middle in the clouds, from the planet's centre (km).
    pub at: [f32; 3],
    /// Its light now in every direction, cd as the scene's lights have them.
    pub light: f32,
    /// Where it meets the ground, from the planet's centre (km). 0: nowhere.
    pub ground: [f32; 3],
    /// The shape of its bolt follows from it.
    pub seed: u32,
    /// The colour of its light (linear).
    pub colour: [f32; 3],
    pub _pad: u32,
}

/// The flashes of a sky at one moment.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Flashes(pub [FlashRow; MOST]);

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;

    #[test]
    fn the_shader_has_the_same_row() {
        assert_eq!(std::mem::size_of::<FlashRow>(), 48);
        let source = include_str!("shaders/atmosphere_composite.wgsl");
        assert!(source.contains("const FLASH_WORDS: u32 = 3u;"));
    }
}
