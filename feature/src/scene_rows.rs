//! The sky's scene rows: the atmosphere components' rows (a row join, see
//! `helio_scene_join::RowJoin`); a planet placed at its owner is centred on
//! the owner's position. And the level's wind, which carries the clouds (the
//! foliage api's wind rows, none without that plugin), packed into one row.
use crate::changes::{CloudState, CloudStateRow};
use helio_scene_join::{BufferKey, Placement, RowJoin, RowJoinKeys, RowTable};

/// An atmosphere centred on its owner (`rows_atmospheres.wgsl`): reads the owner's
/// transform without writing positions (the pass rebases the centre).
const ATMOSPHERE_PLACEMENT: Placement =
    Placement::new("atmospheres", include_str!("rows_atmospheres.wgsl")).reads_owner();

/// Words of the atmosphere row ([`crate::AtmosphereRow`]).
const ATMOSPHERE_WORDS: u32 = (std::mem::size_of::<crate::AtmosphereRow>() / 4) as u32;
/// `AtmosphereSourceRow`: the [`crate::AtmosphereRow`] pass row, its centre in
/// the owner's space.
pub const ATMOSPHERE_SOURCE_ROW_BYTES: u64 = ATMOSPHERE_WORDS as u64 * 4;

pub const ATMOSPHERES_KEY: BufferKey = BufferKey::of("atmospheres");

/// How many skies the game may keep the clouds of.
const SKIES: u32 = 4;

/// The sky's row join, from the atmosphere rows at `atmospheres` and what the
/// game says of their clouds at `clouds` ([`crate::changes::CloudState`]).
pub fn scene_rows(
    device: &wgpu::Device,
    keys: RowJoinKeys,
    atmospheres: BufferKey,
    clouds: BufferKey,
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
                "Sky Rows Wind",
                crate::atmosphere::LEVEL_WIND.key(),
                BufferKey::of(helio_foliage_api::WIND_SOURCES_BUFFER),
                helio_foliage_api::WIND_SOURCE_ROW_BYTES,
                (helio_foliage_api::WIND_SOURCE_ROW_BYTES / 4) as u32,
                0,
            )
            .gated_on(helio_foliage_api::GLOBAL_WIND_MARK_WORD)
            .packed(1),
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
        ],
    )
}
