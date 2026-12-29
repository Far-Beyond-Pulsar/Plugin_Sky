//! Sky (`pulsar.sky`): the component crate of the plugin that owns the
//! level's sky.
//!
//! - The component ([`component`]): [`AtmosphereComponent`], a planet's air
//!   and its clouds; a level has one over its ground ([`level_atmosphere`])
//!   and one more for each planet.
//! - What its simulated weather is made from: [`ClimateComponent`], on the same
//!   object ([`climate`]).
//! - Its row ([`AtmosphereSourceRow`]): the atmosphere row SceneDB derives
//!   from the authored value; the plugin's row join places a planet at its
//!   owner (`helio_pass_sky::scene_rows`).
//! - The plugin's Helio feature ([`render_features`]:
//!   `helio_pass_sky::SkyFeature`, the atmosphere's tables, the clouds and
//!   the sky composite; it publishes the frame's `sky`, `sun_visibility`
//!   and `sun_transmittance`), its scene rows ([`register_columns`],
//!   [`derivation`]) and what its level rule (one sky over the ground,
//!   [`ONE_GROUND_SKY`]) reads ([`ground_skies`]).
//!
//! This crate registers nothing itself: the plugin's root crate
//! (`sky_plugin`) submits the component class, the scene rows, the feature
//! and the level rule, in one place.

#[cfg(feature = "gpu")]
mod rows;
#[cfg(feature = "gpu")]
pub use rows::*;

pub mod climate;
pub mod clouds;
pub mod component;
pub mod ground;
pub mod lightning;
pub mod planets;
mod storms;
pub mod weather;
pub use climate::{
    CLIMATE_CLASS, CLIMATE_NUMBERS, ClimateComponent, ClimateKind, ClimateSubstance,
    SubstanceSource,
};
pub use ground::{AirPreset, same_sky, sky_for_air, sky_on_ground};

pub use component::*;
pub use planets::{SKY_NUMBERS, SkyKind};

use pulsar_scenedb::{Entity, World};

/// The sky's class name.
pub const ATMOSPHERE_CLASS: &str = "AtmosphereComponent";

/// Why adding a second sky over the ground is refused.
pub const ONE_GROUND_SKY: &str = "This level already has a sky over its ground (an AtmosphereComponent); a level has one. Edit it in World Settings, or place the new one on a planet.";

/// Every attached [`AtmosphereComponent`] instance, enabled or not, in
/// level order (a level file's order).
pub fn atmospheres(world: &World) -> Vec<Entity> {
    let instances: Vec<Entity> = world
        .query::<&AtmosphereComponent>()
        .map(|(instance, _)| instance)
        .collect();
    engine_backend::scene::level_rules::attached_in_level_order(world, instances.into_iter())
}

/// Whether `sky` is the sky over the level's ground, of which a level has at
/// most one: a planet's air is as many as there are planets.
pub fn over_the_ground(sky: &AtmosphereComponent) -> bool {
    sky.placement == AtmospherePlacement::GroundAtOrigin
}

/// The [`atmospheres`] over the level's ground ([`over_the_ground`]).
pub fn ground_skies(world: &World) -> Vec<Entity> {
    let mut skies = atmospheres(world);
    skies.retain(|instance| {
        world
            .get::<AtmosphereComponent>(*instance)
            .is_some_and(over_the_ground)
    });
    skies
}

/// The level's sky, the instance and its owner object: the one over its
/// ground, or in a level of planets the first planet's.
pub fn level_atmosphere(world: &World) -> Option<(Entity, Entity)> {
    let ground = ground_skies(world).first().copied();
    let instance = ground.or_else(|| atmospheres(world).first().copied())?;
    Some((
        instance,
        pulsar_scene_model::attachments::owner_of(world, instance)?,
    ))
}
