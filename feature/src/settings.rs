//! The sky's host settings, described once (as `helio_settings` describes
//! the renderer's). What a sky looks like is its component's.

use helio_settings::{choice, pick, toggle, Choice, Group, Resolved};

const QUALITIES: &[Choice] = &[
    choice("low", "Low"),
    choice("medium", "Medium"),
    choice("high", "High"),
    choice("ultra", "Ultra"),
];

const LIGHTINGS: &[Choice] = &[
    choice("octaves", "Approximate"),
    choice("network", "Path Traced Fit"),
];

/// The sky's quality. A host lists it with its other settings groups.
pub static SKY: Group = Group {
    key: "sky",
    title: "Sky",
    description: "How finely the clouds are marched, and how the air in front of far land is applied",
    settings: &[
        pick(
        "cloud_quality",
        "Cloud Quality",
        "Clouds",
        QUALITIES,
        "high",
        "Steps along each view ray through the clouds and along the sun through their shadow \
         map: Low about half of High, Ultra about half again. More resolve thinner shapes and \
         cost more",
        ),
        pick(
            "cloud_lighting",
            "Cloud Lighting",
            "Clouds",
            LIGHTINGS,
            "octaves",
            "How light that bounces many times inside a cloud is worked out. Approximate: a few \
             scaled copies of the first bounce, which leaves thick clouds too dark. Path Traced \
             Fit: two small networks trained on path traced clouds, brighter and closer to the \
             truth, for a little more work at each step",
        ),
        toggle(
            "clouds_in_sky_light",
            "Clouds In Sky Light",
            "Clouds",
            true,
            "Let the clouds round the eye change the light the sky gives surfaces, fog and \
             reflections: a few hundred rays through them, spread over eight frames",
        ),
        toggle(
            "aerial_colour_transmittance",
            "Aerial Perspective In Colour",
            "Air",
            true,
            "Dim far land by the air's transmittance per colour (the air takes blue first, so far rock keeps its warm red and browns): two plain full-screen blends instead of one, about one more read and write of the lit picture. Off: one grey transmittance, their mean, which turns far land bluer and flatter",
        ),
    ],
};

/// How finely the clouds are marched: the overrides of `cloud_trace.wgsl`
/// and `cloud_shadow_map.wgsl`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CloudQuality {
    Low,
    Medium,
    #[default]
    High,
    Ultra,
}

impl CloudQuality {
    pub const ALL: [Self; 4] = [Self::Low, Self::Medium, Self::High, Self::Ultra];

    /// A view ray's steps: at least, at most, and per layer thickness.
    pub(crate) fn trace_constants(self) -> [(&'static str, f64); 3] {
        let (least, most, per_thickness) = match self {
            Self::Low => (16.0, 48.0, 24.0),
            Self::Medium => (20.0, 64.0, 32.0),
            Self::High => (24.0, 96.0, 40.0),
            Self::Ultra => (32.0, 144.0, 56.0),
        };
        [
            ("CLOUD_MIN_STEPS", least),
            ("CLOUD_MAX_STEPS", most),
            ("CLOUD_STEPS_PER_THICKNESS", per_thickness),
        ]
    }

    /// A shadow map texel's steps towards the sun.
    pub(crate) fn shadow_constants(self) -> [(&'static str, f64); 1] {
        let steps = match self {
            Self::Low => 20.0,
            Self::Medium => 28.0,
            Self::High => 40.0,
            Self::Ultra => 56.0,
        };
        [("CLOUD_SHADOW_STEPS", steps)]
    }
}

/// How the light scattered more than once in the clouds is found
/// (`shaders/cloud_light.wgsl`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CloudLighting {
    /// Octaves of the light scattered once (Wrenninge).
    #[default]
    Octaves,
    /// The networks fitted to path traced clouds.
    Network,
}

/// How the clouds are marched and lit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CloudDrawing {
    pub quality: CloudQuality,
    pub lighting: CloudLighting,
}

impl CloudDrawing {
    /// The overrides of `cloud_trace.wgsl`.
    pub(crate) fn trace_constants(self) -> [(&'static str, f64); 4] {
        let [least, most, per_thickness] = self.quality.trace_constants();
        let fitted = f64::from(u8::from(self.lighting == CloudLighting::Network));
        [least, most, per_thickness, ("CLOUD_FITTED_LIGHT", fitted)]
    }
}

/// The sky's settings in a graph build ([`SKY`] describes them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkySettings {
    pub clouds: CloudDrawing,
    /// The air's transmittance per colour in the composite (two draws);
    /// off, one grey number (one draw).
    pub aerial_colour_transmittance: bool,
    /// The clouds round the eye are measured into the sky's light
    /// (`SkyFrame.cover_sky`).
    pub clouds_in_sky_light: bool,
}

impl Default for SkySettings {
    fn default() -> Self {
        Self {
            clouds: CloudDrawing::default(),
            aerial_colour_transmittance: true,
            clouds_in_sky_light: true,
        }
    }
}

impl SkySettings {
    /// The settings `settings` (of [`SKY`]) hold.
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &SKY));
        Self {
            clouds: CloudDrawing {
                quality: match settings.text("cloud_quality") {
                    "low" => CloudQuality::Low,
                    "medium" => CloudQuality::Medium,
                    "ultra" => CloudQuality::Ultra,
                    _ => CloudQuality::High,
                },
                lighting: match settings.text("cloud_lighting") {
                    "network" => CloudLighting::Network,
                    _ => CloudLighting::Octaves,
                },
            },
            aerial_colour_transmittance: settings.bool("aerial_colour_transmittance"),
            clouds_in_sky_light: settings.bool("clouds_in_sky_light"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_settings::Value;

    #[test]
    fn host_defaults_are_the_default_settings() {
        assert_eq!(
            SkySettings::from_settings(&SKY.defaults()),
            SkySettings::default()
        );
    }

    #[test]
    fn every_choice_is_its_own_quality_and_steps_rise_with_it() {
        let qualities: Vec<CloudQuality> = QUALITIES
            .iter()
            .map(|option| {
                let settings = SKY.resolve(|key| {
                    (key == "cloud_quality").then(|| Value::Text(option.value.into()))
                });
                SkySettings::from_settings(&settings).clouds.quality
            })
            .collect();
        assert_eq!(qualities, CloudQuality::ALL);
        for pair in CloudQuality::ALL.windows(2) {
            for (lower, higher) in pair[0]
                .trace_constants()
                .iter()
                .zip(pair[1].trace_constants())
            {
                assert!(lower.1 < higher.1, "{pair:?} {}", lower.0);
            }
            assert!(pair[0].shadow_constants()[0].1 < pair[1].shadow_constants()[0].1);
        }
    }

    /// The air's colour transmittance is on unless a project turns it off.
    #[test]
    fn the_colour_transmittance_is_on_by_default_and_reaches_the_settings() {
        assert!(SkySettings::default().aerial_colour_transmittance);
        let off =
            SKY.resolve(|key| (key == "aerial_colour_transmittance").then_some(Value::Bool(false)));
        assert!(!SkySettings::from_settings(&off).aerial_colour_transmittance);
    }

    /// The clouds light the sky's light unless a project turns it off.
    #[test]
    fn clouds_in_sky_light_is_on_by_default_and_reaches_the_settings() {
        assert!(SkySettings::default().clouds_in_sky_light);
        let off = SKY.resolve(|key| (key == "clouds_in_sky_light").then_some(Value::Bool(false)));
        assert!(!SkySettings::from_settings(&off).clouds_in_sky_light);
    }

    /// Every way to light the clouds reaches the settings, and the shader.
    #[test]
    fn every_choice_is_its_own_lighting() {
        let lightings: Vec<CloudDrawing> = LIGHTINGS
            .iter()
            .map(|option| {
                let settings = SKY.resolve(|key| {
                    (key == "cloud_lighting").then(|| Value::Text(option.value.into()))
                });
                SkySettings::from_settings(&settings).clouds
            })
            .collect();
        assert_eq!(
            lightings.iter().map(|c| c.lighting).collect::<Vec<_>>(),
            [CloudLighting::Octaves, CloudLighting::Network]
        );
        assert_eq!(
            lightings
                .iter()
                .map(|c| c.trace_constants()[3])
                .collect::<Vec<_>>(),
            [("CLOUD_FITTED_LIGHT", 0.0), ("CLOUD_FITTED_LIGHT", 1.0)]
        );
        assert!(include_str!("shaders/cloud_trace.wgsl")
            .contains("override CLOUD_FITTED_LIGHT: bool = false;"));
    }

    /// The default quality's steps are the shaders' own defaults.
    #[test]
    fn the_default_quality_is_the_shaders_default() {
        let trace = include_str!("shaders/cloud_trace.wgsl");
        let shadow = include_str!("shaders/cloud_shadow_map.wgsl");
        let high = CloudQuality::default();
        for (name, value) in high.trace_constants() {
            assert!(
                trace.contains(&format!("override {name}: f32 = {value:.1};")),
                "{name}"
            );
        }
        let (name, value) = high.shadow_constants()[0];
        assert!(
            shadow.contains(&format!("override {name}: u32 = {value}u;")),
            "{name}"
        );
    }
}
