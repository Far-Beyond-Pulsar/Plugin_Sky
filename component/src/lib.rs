//! Sky (`pulsar.sky`): the component crate of the plugin that owns the
//! level's sky.
//!
//! - The component ([`component`]): [`AtmosphereComponent`], a planet's air
//!   and its clouds; a level has one ([`level_atmosphere`]).
//! - Its row ([`AtmosphereSourceRow`]): the atmosphere row SceneDB derives
//!   from the authored value; the plugin's row join places a planet at its
//!   owner (`helio_pass_sky::scene_rows`).
//! - The plugin's Helio feature ([`render_features`]:
//!   `helio_pass_sky::SkyFeature`, the atmosphere's tables, the clouds and
//!   the sky composite; it publishes the frame's `sky`, `sun_visibility`
//!   and `sun_transmittance`), its scene rows ([`register_columns`],
//!   [`derivation`]) and what its level rule (one sky, [`ONE_ATMOSPHERE`])
//!   reads ([`atmospheres`]).
//!
//! This crate registers nothing itself: the plugin's root crate
//! (`sky_plugin`) submits the component class, the scene rows, the feature
//! and the level rule, in one place.

#[cfg(feature = "gpu")]
mod rows;
#[cfg(feature = "gpu")]
pub use rows::*;

pub mod component;
pub mod ground;
pub use ground::{AirPreset, same_sky, sky_for_air, sky_on_ground};

pub use component::*;

use pulsar_scenedb::{Entity, World};

/// The sky's class name.
pub const ATMOSPHERE_CLASS: &str = "AtmosphereComponent";

/// Why adding a second atmosphere is refused.
pub const ONE_ATMOSPHERE: &str = "This level already has a sky (an AtmosphereComponent); a level has one. Edit it in World Settings.";

/// Every attached [`AtmosphereComponent`] instance, enabled or not, in
/// level order (a level file's order).
pub fn atmospheres(world: &World) -> Vec<Entity> {
    let instances: Vec<Entity> = world
        .query::<&AtmosphereComponent>()
        .map(|(instance, _)| instance)
        .collect();
    engine_backend::scene::level_rules::attached_in_level_order(world, instances.into_iter())
}

/// The level's sky: its first [`AtmosphereComponent`] instance and that
/// instance's owner object.
pub fn level_atmosphere(world: &World) -> Option<(Entity, Entity)> {
    let instance = *atmospheres(world).first()?;
    Some((
        instance,
        pulsar_scene_model::attachments::owner_of(world, instance)?,
    ))
}

