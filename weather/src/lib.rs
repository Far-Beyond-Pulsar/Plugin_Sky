//! The weather of a planet as state that moves: two layers of air, the vapour
//! and the cloud in the lower one, on a coarse grid round the planet.
//!
//! Air moves between the layers where it is heated or cools, pressure and the
//! planet's turning make the winds, the winds carry the water, and where it is
//! too much for the air it becomes cloud and rain. Nothing is drawn from a
//! formula of place and time. The crate has no dependency and no engine type:
//! it runs the same on a server without a GPU.
//!
//! Start at [`Weather`]. `MODEL.md` has the equations and what they leave out.

mod day;
mod faces;
mod flow;
mod grid;
mod kept;
mod land;
mod math;
mod physics;
mod sky;
mod soil;
mod sound;
mod stirred;
mod storms;
mod weather;
mod worlds;

pub use day::{Day, at_hour};
pub use faces::{BORDER, Faces, between};
pub use grid::{Grid, around, cell_at, direction, place};
pub use kept::{flat, round};
pub use land::Land;
pub use physics::{
    Amounts, Climate, Deck, Drops, Ground, Lightning, SUBSTANCES, Source, Stream, Substance, Sun,
};
pub use sky::{Clouds, Sky};
pub use soil::{Lies, Soil};
pub use stirred::Pattern;
pub use storms::{Dice, Storm};
pub use weather::{Air, Planet, Weather};
pub use worlds::World;
