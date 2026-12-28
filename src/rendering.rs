//! What the sky plugin registers for a game that draws (and the editor). A
//! dedicated server is built without it.

use engine_backend::scene::SceneRowsRegistration;
use engine_backend::subsystems::render::{AnimatedContentRegistration, RenderFeatureRegistration};

/// The sky's settings from the project's `sky` settings.
fn configure_renderer(config: helio::RendererConfig) -> helio::RendererConfig {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    config.with_feature(helio_pass_sky::SkySettings::from_settings(
        &project_settings::resolved(&helio_pass_sky::SKY),
    ))
}

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // The atmosphere's source rows and the row join that places a planet's
    // atmosphere at its owner.
    p.add(SceneRowsRegistration {
        origin: p.origin(),
        name: "sky.rows",
        register_columns: sky_component::register_columns,
        derivation: Some(sky_component::derivation),
    });

    // Wind moves the clouds on the frame clock.
    for (name, watch) in [
        ("sky.clouds", sky_component::watch_clouds as fn(&_) -> _),
        ("sky.clouds_in_the_wind", sky_component::watch_wind),
    ] {
        p.add(AnimatedContentRegistration {
            origin: p.origin(),
            name,
            watch,
            animated: sky_component::clouds_drift,
        });
    }

    // The atmosphere's tables, the clouds and the sky composite, configured
    // from the project's `sky` settings.
    p.add(RenderFeatureRegistration {
        origin: p.origin(),
        features: sky_component::render_features,
        configure: configure_renderer,
    });

    // The project's `sky` settings group.
    p.add(
        pulsar_settings::project::rendering::SettingsGroupRegistration {
            origin: p.origin(),
            group: &helio_pass_sky::SKY,
        },
    );
}
