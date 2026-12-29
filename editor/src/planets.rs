//! What follows when an author changes a sky in the inspector.

use pulsar_scenedb::{Entity, World};
use sky_component::{AtmosphereComponent, SkyKind};

/// Whose sky it is was chosen: its numbers show, to change from there.
pub fn kind_chosen(world: &mut World, _owner: Entity, sky: Entity) {
    if let Some(mut sky) = world.get_mut::<AtmosphereComponent>(sky) {
        sky.take_numbers();
    }
}

/// A number changed: it is no planet's sky any more.
pub fn number_changed(world: &mut World, _owner: Entity, sky: Entity) {
    if let Some(mut sky) = world.get_mut::<AtmosphereComponent>(sky)
        && sky.kind != SkyKind::Custom
    {
        sky.kind = SkyKind::Custom;
    }
}
