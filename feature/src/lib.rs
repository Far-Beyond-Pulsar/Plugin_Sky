//! The sky: the authored atmosphere (Hillaire 2020) with its clouds, and the
//! passes that render it.
//!
//! [`AtmospherePass`] resolves the first enabled [`AtmosphereRow`] row
//! and the first directional light into the atmosphere LUTs and frame that
//! lighting reads, and the clouds' noise and shadow; [`CloudTracePass`]
//! marches the clouds seen from the camera, [`rays`] answers rays that cross
//! them; [`AtmosphereCompositePass`]
//! draws the sky where nothing was drawn, aerial perspective over geometry
//! and the clouds in front of both. Without an atmosphere row none draws
//! anything, and the sky stays the graph's black background.
//!
//! The frame's sky is the atmosphere the camera is in, or the largest in view
//! ([`atmosphere`]); its clouds are the row's cloud layer
//! ([`CloudLayer`], the [`clouds`] module).

mod planets;
mod row;
pub use row::*;
pub mod changes;
pub use changes::CloudStateRow;
pub mod night;
mod texture_files;
mod volume;
pub mod weather;
pub mod weather_map;
pub use texture_files::{file_path, file_source};

#[cfg(feature = "gpu")]
pub mod atmosphere;
#[cfg(feature = "gpu")]
pub mod clouds;
#[cfg(feature = "gpu")]
mod feature;
#[cfg(feature = "host-rows")]
pub mod host_rows;
#[cfg(feature = "gpu")]
pub mod light_grid;
#[cfg(feature = "gpu")]
pub mod rays;
#[cfg(feature = "gpu")]
pub mod scene_rows;
#[cfg(feature = "gpu")]
pub mod sky_texture;
#[cfg(feature = "gpu")]
mod steps;
#[cfg(feature = "gpu")]
pub use atmosphere::ATMOSPHERES;
#[cfg(feature = "gpu")]
pub use atmosphere::{AtmosphereCompositePass, AtmospherePass};
#[cfg(feature = "gpu")]
pub use clouds::CloudTracePass;
#[cfg(feature = "gpu")]
mod settings;
#[cfg(feature = "gpu")]
pub use feature::SkyFeature;
#[cfg(feature = "gpu")]
pub use settings::{CloudDrawing, CloudLighting, CloudQuality, SkySettings, SKY};
