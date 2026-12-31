//! The sky's scene rows: the atmosphere components' rows (a row join, see
//! `helio_scene_join::RowJoin`); a planet placed at its owner is centred on
//! the owner's position.
use crate::changes::{CloudState, CloudStateRow};
use crate::flashes::{FlashRow, Flashes};
use helio_scene_join::{BufferKey, Placement, RowJoin, RowJoinKeys, RowTable};

/// An atmosphere centred on its owner (`rows_atmospheres.wgsl`): reads the owner's
/// transform without writing positions (the pass rebases the centre), and the
/// space it is in, so that a view of another one leaves the sky out.
const ATMOSPHERE_PLACEMENT: Placement =
    Placement::new("atmospheres", include_str!("rows_atmospheres.wgsl"))
        .reads_owner()
        .spaced();

/// Words of the atmosphere row ([`crate::AtmosphereRow`]).
const ATMOSPHERE_WORDS: u32 = (std::mem::size_of::<crate::AtmosphereRow>() / 4) as u32;
/// `AtmosphereSourceRow`: the [`crate::AtmosphereRow`] pass row, its centre in
/// the owner's space.
pub const ATMOSPHERE_SOURCE_ROW_BYTES: u64 = ATMOSPHERE_WORDS as u64 * 4;

pub const ATMOSPHERES_KEY: BufferKey = BufferKey::of("atmospheres");

/// How many skies the game may keep the clouds of, and their lightning.
pub(crate) const SKIES: u32 = 4;

/// The sky's row join, from the atmosphere rows at `atmospheres`, what the
/// game says of their clouds at `clouds` ([`crate::changes::CloudState`]) and
/// their lightning at `flashes` ([`crate::flashes::Flashes`]).
pub fn scene_rows(
    device: &wgpu::Device,
    keys: RowJoinKeys,
    atmospheres: BufferKey,
    clouds: BufferKey,
    flashes: BufferKey,
) -> RowJoin {
    RowJoin::new(
        device,
        "SkyRows",
        keys,
        vec![
            RowTable::new(
                "Sky Rows Atmospheres",
                ATMOSPHERES_KEY,
                atmospheres,
                ATMOSPHERE_SOURCE_ROW_BYTES,
                ATMOSPHERE_WORDS,
                0,
            )
            .placed_by(ATMOSPHERE_PLACEMENT),
            RowTable::new(
                "Sky Rows Clouds",
                crate::atmosphere::CLOUD_STATE.key(),
                clouds,
                std::mem::size_of::<CloudState>() as u64,
                (std::mem::size_of::<CloudStateRow>() / 4) as u32,
                0,
            )
            .records(CloudState::ROWS)
            .gated_on((std::mem::offset_of!(CloudStateRow, sky) / 4) as u32)
            .packed(SKIES * CloudState::ROWS),
            RowTable::new(
                "Sky Rows Lightning",
                crate::atmosphere::FLASHES.key(),
                flashes,
                std::mem::size_of::<Flashes>() as u64,
                (std::mem::size_of::<FlashRow>() / 4) as u32,
                0,
            )
            .records(crate::flashes::MOST as u32)
            .gated_on((std::mem::offset_of!(FlashRow, light) / 4) as u32)
            .packed(SKIES * crate::flashes::MOST as u32),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The word the placement writes the space to is the row's.
    #[test]
    fn the_placement_writes_the_rows_space() {
        let word = std::mem::offset_of!(crate::AtmosphereRow, space) / 4;
        let word = format!("const SPACE_WORD: u32 = {word}u;");
        assert!(ATMOSPHERE_PLACEMENT.wgsl.contains(&word), "{word}");
    }
}
