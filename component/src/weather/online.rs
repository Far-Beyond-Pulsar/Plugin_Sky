//! The simulated weather of a game with several players.
//!
//! Every machine computes it by itself, from the same seed. The server says
//! where in it the game is ([`CLOCK_EVERY`]), and once a day of the weather
//! ([`STATE_EVERY`]) all of it, in parts, since the machines of players round a
//! little differently and weather makes much of little. Who joins late begins
//! with that. All of it is some 330 KB, and 410 KB where the planet has soil.

use std::sync::Arc;

use parking_lot::Mutex;
use pulsar_class::replication::{MAX_PIECE, has_authority};
use pulsar_scene_model::attachments;
use pulsar_scenedb::{Entity, World};

use super::{DAY, WeatherInPlay};

/// Seconds of the game between two words on where it is.
const CLOCK_EVERY: f64 = 10.0;
/// Seconds of the weather between two times that all of it is told.
const STATE_EVERY: f64 = DAY;
/// Bytes of the weather in one message, with room for its head.
const PART: usize = MAX_PIECE - 64;
/// The most parts that there are.
const MOST_PARTS: usize = 128;

#[derive(Default)]
pub(super) struct Online {
    /// Seconds this machine has had it.
    pub age: f64,
    /// What the players were told.
    told: Mutex<Told>,
    /// Where the server's game is, once it said so.
    clock: Option<f64>,
    /// The parts of the server's weather that are here, and of which time.
    parts: Vec<Option<Box<[u8]>>>,
    of: f64,
}

#[derive(Default)]
struct Told {
    /// This machine's `age` at the last word on the time.
    clock: Option<f64>,
    /// When the weather was as it was told last.
    state: Option<f64>,
}

/// What a sky is told under: the same on every machine.
fn key(world: &World, sky: Entity) -> Option<u64> {
    let id = attachments::meta(world, sky)?.id.0;
    Some((id >> 64) as u64 ^ id as u64)
}

/// The key of a sky's message `number`.
fn key_of(sky: u64, number: u8) -> u64 {
    sky.wrapping_add(u64::from(number).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// The server's weather, for its players.
pub fn news(world: &World, anew: bool, say: &mut dyn FnMut(u64, Vec<u8>)) {
    for (sky, weather) in world.query::<&WeatherInPlay>() {
        let Some(shown) = weather.shown.as_ref().filter(|_| !weather.waits) else {
            continue;
        };
        let Some(sky) = key(world, sky) else { continue };
        let mut told = weather.online.told.lock();
        if anew {
            *told = Told::default();
        }
        let age = weather.online.age;
        if told.clock.is_none_or(|at| age - at >= CLOCK_EVERY) {
            told.clock = Some(age);
            let head = [sky.to_le_bytes(), weather.now.to_le_bytes()].concat();
            say(key_of(sky, 0), head);
        }
        let from = &shown.from;
        // It may have begun again, and be earlier.
        if told
            .state
            .is_none_or(|at| (from.at - at).abs() >= STATE_EVERY)
        {
            told.state = Some(from.at);
            let parts = from.state.chunks(PART);
            let count = parts.len() as u8;
            for (number, part) in (1u8..).zip(parts) {
                let mut piece = [sky.to_le_bytes(), from.at.to_le_bytes()].concat();
                piece.extend([number, count]);
                piece.extend_from_slice(part);
                say(key_of(sky, number), piece);
            }
        }
    }
}

/// What the server said of its weather, on a player's machine.
pub fn hear(world: &mut World, _key: u64, piece: &[u8]) -> Result<bool, String> {
    if has_authority(world) {
        return Err("only players are told".into());
    }
    let wrong = || "this is no weather".to_string();
    let (told, rest) = piece.split_first_chunk::<8>().ok_or_else(wrong)?;
    let (at, rest) = rest.split_first_chunk::<8>().ok_or_else(wrong)?;
    let (told, at) = (u64::from_le_bytes(*told), f64::from_le_bytes(*at));
    if !at.is_finite() {
        return Err(wrong());
    }
    // One of its parts, or where it is.
    let part = match rest {
        [] => None,
        [number, count, part @ ..] => {
            let (number, count) = (usize::from(*number), usize::from(*count));
            if number == 0 || number > count || count > MOST_PARTS {
                return Err(wrong());
            }
            Some((number, count, part))
        }
        _ => return Err(wrong()),
    };
    let sky = world
        .query::<&WeatherInPlay>()
        .map(|(sky, _)| sky)
        .find(|sky| key(world, *sky) == Some(told));
    let Some(mut weather) = sky.and_then(|sky| world.get_mut::<WeatherInPlay>(sky)) else {
        return Ok(false);
    };
    let online = &mut weather.online;
    let Some((number, count, part)) = part else {
        online.clock = Some(at);
        return Ok(true);
    };
    if online.of != at || online.parts.len() != count {
        online.of = at;
        online.parts = vec![None; count];
    }
    online.parts[number - 1] = Some(part.into());
    Ok(true)
}

impl WeatherInPlay {
    /// Does as the server said.
    pub(super) fn follow(&mut self) {
        let parts = &mut self.online.parts;
        let all: Option<Vec<_>> = parts.iter().map(Option::as_deref).collect();
        if let Some(state) = all.filter(|all| !all.is_empty()) {
            let state: Arc<[u8]> = state.concat().into();
            // They are kept no longer, and the next ones are of another time.
            parts.clear();
            self.wanted = self.wanted.max(self.online.of);
            self.begin(self.asked.clone(), Some(state));
        }
        if let Some(clock) = self.online.clock {
            // Its word took a moment to arrive: a little off is as good.
            self.wanted = clock;
        }
        self.online.clock = None;
    }
}
