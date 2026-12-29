//! What follows when an author changes a climate in the inspector.

use pulsar_scenedb::{Entity, World};
use sky_component::{ClimateComponent, ClimateKind};

/// A kind of planet was chosen: its numbers show, to change from there.
pub fn kind_chosen(world: &mut World, _owner: Entity, climate: Entity) {
    if let Some(mut climate) = world.get_mut::<ClimateComponent>(climate) {
        climate.take_numbers();
    }
}

/// A number changed: it is no kind of planet that has a name any more.
pub fn number_changed(world: &mut World, _owner: Entity, climate: Entity) {
    if let Some(mut climate) = world.get_mut::<ClimateComponent>(climate)
        && climate.kind != ClimateKind::Custom
    {
        climate.kind = ClimateKind::Custom;
    }
}
