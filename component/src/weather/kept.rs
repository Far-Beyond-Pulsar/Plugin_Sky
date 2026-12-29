//! The simulated weather in a saved game: in its sky's component, which begins
//! with it.

use std::sync::Arc;

use base64::Engine as _;
use base64::prelude::BASE64_STANDARD;
use pulsar_scenedb::{Entity, World};
use pulsar_world_registry::SessionScope;

use super::WeatherInPlay;
use crate::AtmosphereComponent;

/// A weather that goes on.
pub(super) struct Kept {
    /// Seconds since it began, where the game is.
    pub now: f64,
    /// The weather at the last step before that.
    pub state: Arc<[u8]>,
}

impl WeatherInPlay {
    /// None until the first of it is ready.
    fn keep(&self) -> Option<String> {
        let shown = self.shown.as_ref().filter(|_| !self.waits)?;
        let mut bytes = self.now.to_le_bytes().to_vec();
        bytes.extend_from_slice(&shown.from.state);
        Some(BASE64_STANDARD.encode(bytes))
    }
}

/// Before the game is saved: the weather goes into its sky's component.
pub fn before_save(world: &mut World, _scope: &mut SessionScope) {
    let kept: Vec<(Entity, String)> = world
        .query::<&WeatherInPlay>()
        .filter_map(|(sky, weather)| Some((sky, weather.keep()?)))
        .collect();
    for (sky, kept) in kept {
        if let Some(mut sky) = world.get_mut::<AtmosphereComponent>(sky) {
            sky.weather_kept = kept;
        }
    }
}

/// What was `kept` of a sky's weather. None: it begins anew.
pub(super) fn begun(kept: &str) -> Option<Kept> {
    if kept.is_empty() {
        return None;
    }
    let read = || {
        let bytes = BASE64_STANDARD.decode(kept).ok()?;
        let (now, state) = bytes.split_first_chunk::<8>()?;
        let now = f64::from_le_bytes(*now);
        now.is_finite().then(|| Kept {
            now,
            state: state.into(),
        })
    };
    let read = read();
    if read.is_none() {
        tracing::error!("the saved weather can not be read: it begins anew");
    }
    read
}
