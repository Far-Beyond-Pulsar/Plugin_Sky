//! The clouds in play as numbers: what a saved game keeps of them, in their
//! sky's component, and what a server tells its players.
//!
//! A player's machine carries the clouds on and closes the holes by itself, so
//! it is told only when something is done to them, and with every word on
//! where they are ([`super::TOLD_EVERY`]).

use std::sync::atomic::Ordering;

use glam::DVec3;
use helio_pass_sky::changes;
use helio_pass_sky::weather::Carried;
use pulsar_class::replication::has_authority;
use pulsar_scene_model::attachments;
use pulsar_scenedb::{Entity, World};
use pulsar_world_registry::SessionScope;

use super::{Change, CloudsInPlay};
use crate::AtmosphereComponent;

/// Numbers of where the wind has carried them, and of each change.
const HEAD: usize = 4;
const EACH: usize = 5;
/// km the server's clouds may be from a player's own without a jump of them
/// there: nobody sees it, and the server's word took a moment to arrive.
const NEAR_ENOUGH: f64 = 0.02;

impl CloudsInPlay {
    pub(super) fn to_numbers(&self) -> Vec<f64> {
        let Carried { drift, phase } = self.carried;
        let mut out = vec![drift.x, drift.y, drift.z, phase];
        for Change { at, radius, amount } in &self.changes {
            out.extend([at.x, at.y, at.z, *radius, *amount]);
        }
        out
    }

    /// None where `numbers` are not clouds.
    pub(super) fn from_numbers(numbers: &[f64]) -> Option<Self> {
        let (head, changes) = numbers.split_at_checked(HEAD)?;
        let are = numbers.iter().all(|number| number.is_finite())
            && changes.len().is_multiple_of(EACH)
            && changes.len() / EACH <= changes::MOST;
        let change = |numbers: &[f64]| Change {
            at: DVec3::from_slice(numbers),
            radius: numbers[3],
            amount: numbers[4].clamp(-1.0, 1.0),
        };
        let clouds = Self {
            carried: Carried {
                drift: DVec3::from_slice(head),
                phase: head[3],
            },
            changes: changes.chunks_exact(EACH).map(change).collect(),
            ..Self::default()
        };
        (are && clouds.changes.iter().all(|change| change.radius > 0.0)).then_some(clouds)
    }

    /// Takes over what the server said of its clouds.
    fn follow(&mut self, told: Self) {
        let off = self.carried.drift - told.carried.drift;
        let turned = self.carried.phase - told.carried.phase;
        // A phase goes round: 0.999 is next to 0.
        let turned = (turned - turned.round()).abs();
        self.changes = told.changes;
        self.changed = true;
        if self.epoch != 0 && off.length() < NEAR_ENOUGH && turned < 1e-6 {
            for change in &mut self.changes {
                change.at += off;
            }
        } else {
            self.carried = told.carried;
            self.since_word = super::TOLD_EVERY;
        }
    }
}

/// Before the game is saved: what is not as the level has it goes into the
/// sky's component, which begins with it ([`begun`]).
pub fn before_save(world: &mut World, _scope: &mut SessionScope) {
    let kept: Vec<_> = world
        .query::<&CloudsInPlay>()
        .map(|(sky, clouds)| (sky, clouds.to_numbers()))
        .collect();
    for (sky, numbers) in kept {
        if let Some(mut sky) = world.get_mut::<AtmosphereComponent>(sky) {
            sky.clouds_kept = numbers;
        }
    }
}

/// The clouds `sky` has when it comes into play.
pub(super) fn begun(sky: &AtmosphereComponent) -> CloudsInPlay {
    if sky.clouds_kept.is_empty() {
        return CloudsInPlay::default();
    }
    CloudsInPlay::from_numbers(&sky.clouds_kept).unwrap_or_else(|| {
        tracing::error!("the saved clouds can not be read: they are as the level has them");
        CloudsInPlay::default()
    })
}

/// What `sky` is told under: the same on every machine.
fn key(world: &World, sky: Entity) -> Option<u64> {
    let id = attachments::meta(world, sky)?.id.0;
    Some((id >> 64) as u64 ^ id as u64)
}

/// The server's clouds, for its players.
pub fn news(world: &World, anew: bool, say: &mut dyn FnMut(u64, Vec<u8>)) {
    for (sky, clouds) in world.query::<&CloudsInPlay>() {
        let told = clouds.told.swap(clouds.version, Ordering::Relaxed);
        if !anew && told == clouds.version {
            continue;
        }
        if let Some(key) = key(world, sky) {
            let numbers = clouds.to_numbers();
            say(key, numbers.iter().flat_map(|n| n.to_le_bytes()).collect());
        }
    }
}

/// What the server said of its clouds, on a player's machine.
pub fn hear(world: &mut World, told: u64, piece: &[u8]) -> Result<bool, String> {
    if has_authority(world) {
        return Err("only players are told".into());
    }
    let (numbers, rest) = piece.as_chunks::<8>();
    let numbers: Vec<_> = numbers.iter().map(|n| f64::from_le_bytes(*n)).collect();
    let clouds = CloudsInPlay::from_numbers(&numbers).filter(|_| rest.is_empty());
    let clouds = clouds.ok_or("these are no clouds")?;
    let sky = world
        .query::<&CloudsInPlay>()
        .map(|(sky, _)| sky)
        .find(|sky| key(world, *sky) == Some(told));
    let Some(mut ours) = sky.and_then(|sky| world.get_mut::<CloudsInPlay>(sky)) else {
        return Ok(false);
    };
    ours.follow(clouds);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clouds() -> CloudsInPlay {
        CloudsInPlay {
            carried: Carried {
                drift: DVec3::new(12.5, 0.0, -3.0),
                phase: 0.25,
            },
            changes: vec![Change {
                at: DVec3::new(1.0, 6361.0, 2.0),
                radius: 0.5,
                amount: -0.75,
            }],
            ..CloudsInPlay::default()
        }
    }

    #[test]
    fn clouds_are_the_same_after_they_were_kept() {
        let numbers = clouds().to_numbers();
        let again = CloudsInPlay::from_numbers(&numbers).unwrap();
        assert_eq!(again.carried, clouds().carried);
        assert_eq!(again.changes, clouds().changes);
        for wrong in [
            &numbers[..3],
            &numbers[..6],
            &[f64::NAN; 4],
            &[0.0; HEAD + EACH],
            &[1.0; HEAD + EACH * (changes::MOST + 1)],
        ] {
            assert!(CloudsInPlay::from_numbers(wrong).is_none(), "{wrong:?}");
        }
    }

    #[test]
    fn a_player_near_the_server_keeps_its_own_place() {
        let mut ours = clouds();
        ours.epoch = 1;
        ours.carried.drift.x += 0.01;
        ours.changes.clear();
        ours.follow(clouds());
        assert_eq!(ours.carried.drift.x, 12.51);
        assert!((ours.changes[0].at.x - 1.01).abs() < 1e-12);
        assert_eq!(ours.since_word, 0.0);

        ours.carried.drift.x += 1.0;
        ours.follow(clouds());
        assert_eq!(ours.carried, clouds().carried);
        assert_eq!(ours.changes, clouds().changes);
        let word = ours.picture(1, false, 0.0).unwrap().0[0];
        assert_eq!((word.epoch, word.at[0]), (2, 12.5), "it says so at once");
    }
}
