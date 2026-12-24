//! The sky as a feature: the nodes it adds to preset graphs.
//!
//! The atmosphere's tables run at [`Slot::Prepare`], publishing the clouds'
//! shadow as the frame's sun transmittance for what lights points under
//! them (fog, GI); the clouds' trace joins at [`Slot::LightingInputs`], once
//! the depth is complete, publishing the sun's visibility under the clouds; the composite runs over the lit scene
//! at [`Slot::Lighting`] (before the overlays, which are not seen through
//! the air).

use helio_feature_api::{BuildEnv, Feature, FeatureRegistrar, NodeDescriptor, ParamDesc};
use helio_frame_api::lighting::sun_transmittance;
use helio_frame_api::rays::stream::RegisterRayTracer;
use helio_frame_api::{media, sampling, FrameNode, Slot};

use crate::clouds::{ATMOSPHERE_CLOUDS, ATMOSPHERE_CLOUD_DEPTH};
use crate::{AtmosphereCompositePass, AtmospherePass, CloudTracePass, SkySettings, ATMOSPHERES};

/// The scene buffers its clouds come from.
const ROWS: &[&str] = &[ATMOSPHERES.name()];

/// The sky's settings in the graph being built.
fn sky_settings(env: &BuildEnv<'_>) -> SkySettings {
    env.setting::<SkySettings>().copied().unwrap_or_default()
}

/// Atmosphere and clouds ([`crate`]).
pub struct SkyFeature;

impl Feature for SkyFeature {
    fn id(&self) -> &'static str {
        "helio.sky"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        // What shader hot reload may swap without rebuilding the graph.
        registrar.swappable::<AtmospherePass>();
        registrar.swappable::<CloudTracePass>();
        registrar.swappable::<AtmosphereCompositePass>();
        registrar.consumes(ATMOSPHERES);
        registrar.consumes(helio_light_api::DIRECTIONAL_LIGHTS_ROW);
        registrar.medium_tracer(crate::rays::tracer());
        registrar.node(
            NodeDescriptor::new(
                "helio.pass.atmosphere",
                "Sky: Atmosphere Tables",
                "Passes: Scene Prep",
                "Atmosphere lookup tables and the resolved sky frame. Idle without an atmosphere component.",
                |build| {
                    let quality = sky_settings(build.env).cloud_quality;
                    let sun = sun_transmittance::request(build.env);
                    build.graph.add_pass(Box::new(AtmospherePass::shadowing(
                        build.env.device,
                        quality,
                        sun,
                    )));
                    Ok(())
                },
            )
            .with_param(ParamDesc::boolean("enabled", "Enabled", true))
            .with_generated_pins()
            .once_per_frame()
            .in_slot(Slot::Prepare, 0),
        );
        registrar.node(
            NodeDescriptor::new(
                "helio.pass.cloud_trace",
                "Sky: Cloud Trace",
                "Passes: Lighting",
                "The clouds' sun visibility over the finished depth, for deferred lighting. Idle without clouds.",
                |build| {
                    // The march's start is jittered by the frame's blue noise.
                    sampling::request(build)?;
                    let settings = sky_settings(build.env);
                    let pass =
                        CloudTracePass::with_quality(build.env.device, settings.cloud_quality)
                            .with_sky_light(settings.clouds_in_sky_light);
                    build.graph.add_pass(Box::new(pass));
                    // The sky's composite draws the clouds (what water reflects is
                    // that image); the frame's other media go around them.
                    media::publish_layer(
                        build.env,
                        media::MediaLayer {
                            colour: ATMOSPHERE_CLOUDS,
                            info: ATMOSPHERE_CLOUD_DEPTH,
                            metres: 1000.0,
                            in_scene_colour: true,
                            rows: ROWS,
                        },
                    )
                },
            )
            .with_param(ParamDesc::boolean("enabled", "Enabled", true))
            .with_generated_pins()
            .in_slot(Slot::LightingInputs, 10),
        );
        registrar.node(
            NodeDescriptor::new(
                "helio.pass.atmosphere_composite",
                "Sky: Composite",
                "Passes: Overlays",
                "Composites the sky and aerial perspective over the lit scene.",
                |build| {
                    let pass = AtmosphereCompositePass::new(
                        build.env.device,
                        build.env.scene_format(),
                        sky_settings(build.env).aerial_colour_transmittance,
                    );
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_param(ParamDesc::boolean("enabled", "Enabled", true))
            .with_generated_pins()
            .in_slot(Slot::Lighting, 0),
        );
    }
}
