//! What the sky plugin registers for a game (and the editor): every runtime
//! contribution, grouped by the engine seam it plugs into.

use engine_backend::scene::class_spec::ActorTable;
use engine_backend::scene::game_hooks::BeforeSaveRegistration;
use engine_backend::scene::level_rules::LevelSingletonRegistration;
use engine_backend::scene::{ClassSpec, ComponentsBuilder};
use pulsar_class::replication::ReplicatedStateRegistration;
use pulsar_world_registry::{ComponentEventRegistration, System, systems::COMPONENTS};
use sky_component::{
    ATMOSPHERE_CLASS, AtmosphereComponent, ClimateComponent, ONE_GROUND_SKY, clouds, lightning,
    over_the_ground, weather,
};

/// Moves the simulated weather on, in the editor too: there it is as a game
/// begins.
const WEATHER: System = System::new("pulsar.sky.weather", weather::step)
    .after(&[COMPONENTS])
    .while_editing(weather::is_at_work);
/// Carries the clouds on, after the scripts changed them.
/// In a level that is edited they go on only by the preview clock.
const CLOUDS: System = System::new("pulsar.sky.clouds", clouds::step)
    .after(&[COMPONENTS, "pulsar.sky.weather"])
    .while_editing(clouds::is_in_play);

/// Shows the lightning of the weather and tells of it, in the clouds as they are
/// now.
const LIGHTNING: System =
    System::new("pulsar.sky.lightning", lightning::step).after(&["pulsar.sky.clouds"]);

// What the sky tells scripts. Class-scoped, so it is a link-time registration.
inventory::submit! {
    ComponentEventRegistration {
        class_name: ATMOSPHERE_CLASS,
        descriptor: lightning::struck_descriptor,
        declaration: lightning::struck_declaration,
    }
}

/// Everything the sky plugin registers for a game.
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // ── Component classes ───────────────────────────────────────────────────

    // In play its clouds are the game's too: they are where it says, and it can
    // take from them.
    p.components().class::<AtmosphereComponent>(ClassSpec {
        systems: &[WEATHER, CLOUDS, LIGHTNING],
        actor: Some(ActorTable::of_world::<AtmosphereComponent>()),
        ..ClassSpec::default()
    });
    p.components()
        .class::<ClimateComponent>(ClassSpec::default());
    p.add(pulsar_air::clouds::CloudsRegistration {
        origin: p.origin(),
        name: "sky.clouds",
        over: clouds::over,
        change: clouds::change,
        rain: clouds::rain,
    });
    p.add(pulsar_air::weather::WeatherRegistration {
        origin: p.origin(),
        name: "sky.weather",
        at: clouds::weather_at,
    });
    p.add(pulsar_air::lightning::LightningRegistration {
        origin: p.origin(),
        name: "sky.lightning",
        around: lightning::around,
    });
    p.add(BeforeSaveRegistration {
        origin: p.origin(),
        name: "sky.clouds",
        before_save: clouds::before_save,
    });
    p.add(BeforeSaveRegistration {
        origin: p.origin(),
        name: "sky.weather",
        before_save: weather::before_save,
    });
    // Players have the server's weather, and see its clouds.
    p.add(ReplicatedStateRegistration {
        origin: p.origin(),
        name: "sky.weather",
        news: weather::news,
        hear: weather::hear,
    });
    p.add(ReplicatedStateRegistration {
        origin: p.origin(),
        name: "sky.clouds",
        news: clouds::news,
        hear: clouds::hear,
    });

    // ── Scene ───────────────────────────────────────────────────────────────

    // A level has one sky over its ground (#1057): a second would only fight
    // the first. Every planet may have air of its own.
    p.add(LevelSingletonRegistration {
        origin: p.origin(),
        class_name: ATMOSPHERE_CLASS,
        refusal: ONE_GROUND_SKY,
        instances: sky_component::ground_skies,
        is: |value| value.downcast_ref().is_some_and(over_the_ground),
        held: |world, instance| {
            world
                .get::<AtmosphereComponent>(instance)
                .is_some_and(over_the_ground)
        },
        default_is: true,
        enabled_only: false,
        // Its placement can be edited.
        edits_checked: true,
    });

    #[cfg(feature = "gpu")]
    crate::rendering::build(p);
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "gpu")]
    #[test]
    fn registers_its_feature_and_its_rule() {
        let features =
            engine_backend::subsystems::render::helio_renderer::render_features::plugin_features();
        assert!(
            features.ids().contains(&"helio.sky"),
            "features: {:?}",
            features.ids()
        );
        assert!(
            pulsar_plugins::registered::<
                engine_backend::scene::level_rules::LevelSingletonRegistration,
            >()
            .any(|rule| rule.class_name == sky_component::ATMOSPHERE_CLASS)
        );
    }

    /// Every registration of the plugin names this root, so it resolves to
    /// the plugin's id.
    #[test]
    fn every_registration_resolves_to_the_plugin() {
        let ours: Vec<_> = pulsar_plugins::contributions()
            .into_iter()
            .filter(|summary| summary.origin == pulsar_plugins::origin!())
            .collect();
        assert!(
            ours.iter()
                .any(|summary| summary.category == "component.class")
        );
        for summary in &ours {
            assert_eq!(
                pulsar_plugins::plugin_of(summary.origin).map(|plugin| plugin.id.as_str()),
                Some("pulsar.sky"),
                "{summary:?}"
            );
        }
    }
}
