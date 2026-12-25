//! The sky in the level editor (#1057): its Create entry and its World
//! Settings section, which the plugin's root registers through the level
//! editor's extension points (`ui_level_editor::extend`).
//!
//! A level has one sky over its ground: an `AtmosphereComponent`
//! ([`sky_component::level_atmosphere`]). Without one the sky renders black.
//! The section shows that sky's properties when the level has one and a
//! button that creates it (with a sun, the clear-day starter setup when the
//! lights offer it) when it does not. The airs around a level's planets are
//! their planets' components, edited where the planet is.

use sky_component::AtmosphereComponent;
use ui_level_editor::LevelEditorState;
use ui_level_editor::commands::{CommandResult, TypedComponent};
use ui_level_editor::extend::{add_object, apply_environment_preset};
use ui_level_editor::scene_edit::{ObjectType, Transform};

/// Name of the object [`create_sky`] adds.
pub const SKY_OBJECT_NAME: &str = "Sky";

/// Add the level's sky: an object named [`SKY_OBJECT_NAME`] holding a
/// default (Earth) `AtmosphereComponent`, as one undoable command, and
/// select it. Refused with a message when the level already has one.
pub fn create_sky(state: &mut LevelEditorState) -> CommandResult {
    add_object(
        state,
        SKY_OBJECT_NAME,
        ObjectType::Empty,
        Transform::default(),
        vec![TypedComponent::new(AtmosphereComponent::default())],
    )
}

/// The Create menu's text for the sky.
pub fn menu_label() -> String {
    rust_i18n::t!("LevelEditor.Create.Sky").to_string()
}

/// The section's create button: an atmosphere without a directional sun
/// has zero illuminance and composites as a black sky, so start with the
/// clear-day setup (a sky and a sun) when the project's lights offer it.
pub fn create_sky_with_sun(state: &mut LevelEditorState) -> CommandResult {
    let preset = apply_environment_preset(state, "clear_day");
    if preset.changed {
        preset
    } else {
        create_sky(state)
    }
}

/// The section's line about the level's sky on `object`, `enabled` or not.
pub fn describe(object: &str, enabled: bool) -> String {
    if enabled {
        rust_i18n::t!("Sky.Section.Active", object = object).to_string()
    } else {
        rust_i18n::t!("Sky.Section.Disabled", object = object).to_string()
    }
}
