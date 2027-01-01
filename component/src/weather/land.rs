//! The land that a sky's weather blows over: what the scene says is solid and
//! liquid of the planet in the middle of that sky ([`pulsar_solids`],
//! [`pulsar_liquids`]). It names no kind of terrain and no kind of water.
//!
//! The game's thread only finds the planet. The weather's thread asks it for its
//! ground ([`SolidSource::round_map`]), once for each planet.

use std::sync::Arc;

use glam::{DQuat, DVec3};
use pulsar_liquids::{Liquids, Surface};
use pulsar_scenedb::World;
use pulsar_solids::round::{FACES, OnFace, RoundArea};
use pulsar_solids::{Placement, Region, SolidSource};
use weather_sim::{Ground, Land};

use super::SIDE;

/// Places along a face where a planet is asked for its ground: 16 in each cell.
const PLACES: u32 = 4 * SIDE as u32;
/// Rows of them at a time. Between two the weather may be told to stop.
const ROWS: u32 = 8;
/// How far the middles of a planet and its sky, or its sea, may be from each
/// other, as a share of its radius.
const SAME_MIDDLE: f64 = 0.01;
/// Rain that land takes which does not say what it is made of (kg/m²), and how
/// full of that it begins, at most.
const PLAIN: [f64; 2] = [100.0, 0.3];

/// Rain that the ground of a surface type takes (kg/m²), how full of that it is
/// before any weather, and how loose it is when it is dry. None: it is no soil
/// that is known here.
fn soil(surface: &str) -> Option<[f64; 3]> {
    Some(match surface {
        "grass" => [150.0, 0.5, 0.0],
        "mud" => [200.0, 0.9, 0.0],
        "dirt" => [120.0, 0.4, 0.1],
        "snow" | "ice" => [150.0, 0.5, 0.0],
        "sand" => [60.0, 0.05, 1.0],
        "gravel" => [30.0, 0.1, 0.1],
        "stone" => [5.0, 0.2, 0.0],
        _ => return None,
    })
}

/// The planet under a sky.
#[derive(Clone)]
pub(super) struct Under {
    source: Arc<dyn SolidSource>,
    /// How often all of it was replaced.
    anew: u64,
    /// How its ground is turned: in the world as it is found, and against the
    /// sky's planet once it is [`seen_from`](Self::seen_from) that.
    turn: DQuat,
    /// From its middle to its sea, m.
    sea: Option<f64>,
}

impl PartialEq for Under {
    fn eq(&self, other: &Self) -> bool {
        // Turned back by its planet's turn it is not to the bit what it was.
        let turned = self.turn.dot(other.turn).abs() > 1.0 - 1e-9;
        self.is_ground_of(other) && turned && self.sea == other.sea
    }
}

impl std::fmt::Debug for Under {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "a planet with its sea at {:?} m", self.sea)
    }
}

impl Under {
    /// The same in the axes of a planet that is turned so in the world.
    pub fn seen_from(self, planet: DQuat) -> Self {
        Self {
            turn: planet.inverse() * self.turn,
            ..self
        }
    }

    /// Whether what was read of the other one's ground is this one's too.
    pub fn is_ground_of(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.source, &other.source) && self.anew == other.anew
    }
}

/// What a sky has under it.
pub(super) enum Below {
    /// No ground that goes all the way round.
    Nothing,
    /// A planet that is still being made.
    Coming,
    Planet(Under),
}

/// A solid thing of the scene, and which of its changes were heard.
struct Heard {
    source: Arc<dyn SolidSource>,
    cursor: u64,
    anew: u64,
}

/// The planets of a session's scene.
#[derive(Default)]
pub(super) struct Planets {
    heard: Vec<Heard>,
    all: Vec<(Placement, Under)>,
    coming: Vec<Region>,
}

impl Planets {
    /// Finds them, as they are now.
    pub fn look(&mut self, world: &World) {
        let sources = pulsar_solids::sources(world);
        let sources: Vec<_> = sources
            .into_iter()
            .map(|(_, placed)| placed.source)
            .collect();
        // A level without planets is not asked for its seas.
        let is_round = sources.iter().any(|source| source.ball().is_some());
        let liquids = is_round.then(|| Liquids::placed(world));
        self.look_at(sources.into_iter(), &liquids.unwrap_or_default());
    }

    fn look_at(&mut self, sources: impl Iterator<Item = Arc<dyn SolidSource>>, liquids: &Liquids) {
        self.all.clear();
        self.coming.clear();
        let mut heard = std::mem::take(&mut self.heard);
        for source in sources {
            let Some((ball, place)) = source.ball().zip(source.frame()) else {
                self.coming.extend(source.coming());
                continue;
            };
            let known = heard
                .iter()
                .position(|known| Arc::ptr_eq(&known.source, &source));
            let mut known = known.map_or_else(
                || Heard {
                    source: source.clone(),
                    cursor: 0,
                    anew: 0,
                },
                |at| heard.swap_remove(at),
            );
            let mut changes = Vec::new();
            known.cursor = source.block_changes(known.cursor, &mut changes);
            known.anew += u64::from(changes.contains(&Region::EVERYWHERE));
            let same = SAME_MIDDLE * ball.radius;
            let seas = liquids.still.iter().filter_map(|pool| match pool.surface {
                Surface::Round { centre, radius } => (pool.basin.is_none()
                    && centre.distance(place.position) < same)
                    .then_some(radius),
                Surface::Flat(_) => None,
            });
            let under = Under {
                sea: seas.reduce(f64::max),
                source,
                anew: known.anew,
                turn: place.rotation,
            };
            self.all.push((place, under));
            self.heard.push(known);
        }
    }

    /// What is under the sky of a planet of `radius` metres round `middle`.
    pub fn under(&self, middle: DVec3, radius: f64) -> Below {
        let away = |place: &Placement| place.position.distance(middle);
        let is_its = |(place, _): &&(Placement, Under)| away(place) < SAME_MIDDLE * radius;
        if let Some((_, under)) = self.all.iter().find(is_its) {
            return Below::Planet(under.clone());
        }
        let point = Region {
            min: middle,
            max: middle,
        };
        if self.coming.iter().any(|region| region.holds(&point)) {
            return Below::Coming;
        }
        Below::Nothing
    }
}

/// The highest ground in one place.
#[derive(Clone, Copy)]
struct Top {
    /// From the planet's middle, m.
    height: f64,
    soil: Option<[f64; 3]>,
}

/// The ground of a planet, as it was asked for.
pub(super) struct Tops {
    of: Under,
    /// By face, row and place in it. None where nothing is solid.
    tops: Vec<Option<Top>>,
    /// Its ground without hills or valleys, from its middle.
    radius: f64,
}

fn area(face: usize, first: u32) -> RoundArea {
    let cell = 2.0 * RoundArea::EDGE / f64::from(PLACES);
    RoundArea {
        face: face as u8,
        min: [
            -RoundArea::EDGE,
            f64::from(first).mul_add(cell, -RoundArea::EDGE),
        ],
        cell,
        size: [PLACES, ROWS],
    }
}

/// The parts that a planet is asked for, one after the other.
fn areas() -> impl Iterator<Item = RoundArea> {
    let rows = || (0..PLACES).step_by(ROWS as usize);
    (0..FACES.len()).flat_map(move |face| rows().map(move |first| area(face, first)))
}

impl Tops {
    /// Asks a planet for its ground. None where it does not know it, or on
    /// `stop`.
    pub fn read(of: &Under, stop: &dyn Fn() -> bool) -> Option<Self> {
        profiling::profile_scope!("Weather::Land");
        let radius = of.source.ball()?.radius;
        let mut tops = Vec::with_capacity(FACES.len() * (PLACES * PLACES) as usize);
        let mut map = Vec::new();
        for area in areas() {
            if stop() || !of.source.round_map(&area, &mut map) {
                return None;
            }
            tops.extend(map.iter().map(|top| {
                top.map(|top| Top {
                    height: top.height,
                    soil: soil(top.surface),
                })
            }));
        }
        Some(Self {
            of: of.clone(),
            tops,
            radius,
        })
    }

    /// Whether this is what [`Self::read`] would answer for `under`.
    pub fn are_of(&self, under: &Under) -> bool {
        self.of.is_ground_of(under)
    }

    /// The land for the weather, in the world's axes, with the sea where `under`
    /// has it. `else_` is the ground that does not say what it is.
    pub fn land(&self, under: &Under, else_: Ground, from_soil: bool) -> Option<Land> {
        let sea = under.sea.unwrap_or(0.0);
        let level = under.sea.unwrap_or(self.radius);
        let ground = |top: &Option<Top>| {
            let height = top.map_or(0.0, |top| top.height);
            let ground = if !from_soil {
                else_
            } else if height <= sea {
                Ground::SEA
            } else {
                let [takes, full] = PLAIN;
                let plain = [takes, else_.wet.min(full), else_.loose];
                let [soaks, moist, loose] = top.and_then(|top| top.soil).unwrap_or(plain);
                Ground {
                    wet: 0.0,
                    loose,
                    soaks,
                    moist,
                    ..else_
                }
            };
            Ground {
                height: (height - level).max(0.0),
                ..ground
            }
        };
        let ways = areas().flat_map(|area| {
            let ways: Vec<DVec3> = area.centres().map(|(_, at): (_, OnFace)| at.up()).collect();
            ways
        });
        let places = ways.zip(&self.tops);
        let turned = places.map(|(way, top)| ((under.turn * way).to_array(), ground(top)));
        Land::of(SIDE, turned)
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use parking_lot::Mutex;
    use pulsar_liquids::{Liquid, Pool};
    use pulsar_scenedb::Entity;
    use pulsar_solids::round::Ball;
    use pulsar_solids::{ChangeLog, SolidColumns};

    use super::*;

    const RADIUS: f64 = 1.0e6;
    const MIDDLE: DVec3 = DVec3::new(5.0e6, 0.0, 0.0);

    /// A planet with sand 300 m high on its own +X half, a rock of 4 km in the
    /// middle of that, and a sea floor on the other half.
    #[derive(Default)]
    struct Globe {
        is_made: bool,
        changes: Mutex<ChangeLog>,
    }

    impl SolidSource for Globe {
        fn columns(&self, _: &pulsar_solids::ColumnArea, _: &mut SolidColumns) -> bool {
            true
        }

        fn ball(&self) -> Option<Ball> {
            self.is_made.then_some(Ball { radius: RADIUS })
        }

        fn round_columns(&self, area: &RoundArea, out: &mut SolidColumns) -> bool {
            for (index, at) in area.centres() {
                let (height, surface) = match at.up().x {
                    x if x < 0.0 => (-2000.0, "mud"),
                    x if x < 0.95 => (300.0, "sand"),
                    _ => (4000.0, "granite"),
                };
                out.add_of(index, f64::NEG_INFINITY, RADIUS + height, surface);
            }
            true
        }

        fn changes(&self, cursor: u64, _: &mut Vec<Region>) -> u64 {
            cursor
        }

        fn block_changes(&self, cursor: u64, out: &mut Vec<Region>) -> u64 {
            self.changes.lock().since(cursor, out)
        }

        /// Its own +X is the world's -Z.
        fn frame(&self) -> Option<Placement> {
            self.is_made.then(|| Placement {
                position: MIDDLE,
                rotation: DQuat::from_rotation_y(FRAC_PI_2),
            })
        }

        fn coming(&self) -> Option<Region> {
            (!self.is_made).then(|| Region::around(MIDDLE, DVec3::splat(RADIUS)))
        }
    }

    fn sea(height: f64, basin: bool) -> Pool {
        Pool {
            object: Entity::DANGLING,
            liquid: Liquid::named("water"),
            surface: Surface::Round {
                centre: MIDDLE,
                radius: RADIUS + height,
            },
            basin: basin.then_some(pulsar_liquids::Basin {
                middle: MIDDLE + DVec3::Y * RADIUS,
                rotation: DQuat::IDENTITY,
                half: DVec3::splat(100.0),
            }),
            flow: DVec3::ZERO,
            density: 1000.0,
        }
    }

    fn liquids(still: Vec<Pool>) -> Liquids {
        Liquids {
            still,
            ..Liquids::default()
        }
    }

    fn under(planets: &Planets) -> Under {
        match planets.under(MIDDLE, RADIUS) {
            Below::Planet(under) => under,
            _ => panic!("no planet"),
        }
    }

    const ELSE: Ground = Ground {
        height: 0.0,
        wet: 1.0,
        loose: 0.25,
        soaks: 0.0,
        moist: 0.0,
    };

    #[test]
    fn the_weather_has_the_land_and_the_sea_of_its_planet() {
        let globe = Arc::new(Globe {
            is_made: true,
            ..Globe::default()
        });
        let source: Arc<dyn SolidSource> = globe.clone();
        let mut planets = Planets::default();
        let mut look = |still| {
            planets.look_at([source.clone()].into_iter(), &liquids(still));
            assert!(matches!(planets.under(DVec3::ZERO, RADIUS), Below::Nothing));
            under(&planets)
        };
        // A lake is no sea.
        let dry = look(vec![sea(500.0, true)]);
        assert_eq!(dry.sea, None);
        let wet = look(vec![sea(0.0, false), sea(500.0, true)]);
        assert_eq!(wet.sea, Some(RADIUS));

        let tops = Tops::read(&wet, &|| false).expect("its ground");
        assert!(Tops::read(&wet, &|| true).is_none());
        assert!(tops.are_of(&dry));
        let [top, beside, back] = [[0.0, 0.0, -1.0], [0.0, 0.8, -0.6], [0.0, 0.0, 1.0]];
        let land = tops.land(&wet, ELSE, true).unwrap();
        assert_eq!(land.at(back), Ground::SEA);
        let sand = land.at(beside);
        assert!((sand.height - 300.0).abs() < 1e-6, "{sand:?}");
        let is = |ground: Ground, [soaks, moist, loose]: [f64; 3]| {
            let all = [
                ground.soaks - soaks,
                ground.moist - moist,
                ground.loose - loose,
            ];
            assert!(all.iter().all(|off| off.abs() < 1e-9), "{ground:?}");
            assert_eq!(ground.wet, 0.0);
        };
        is(sand, soil("sand").unwrap());
        // Nobody knows what granite is.
        let rock = land.at(top);
        assert!((rock.height - 4000.0).abs() < 1e-6, "{rock:?}");
        is(rock, [PLAIN[0], PLAIN[1], ELSE.loose]);

        // Without a sea its deep half is mud, and no lower than the planet is.
        let land = tops.land(&dry, ELSE, true).unwrap();
        let mud = land.at(back);
        assert_eq!(mud.height, 0.0);
        is(mud, soil("mud").unwrap());
        // A flood leaves the rock.
        let flood = look(vec![sea(1000.0, false)]);
        let land = tops.land(&flood, ELSE, true).unwrap();
        assert_eq!(land.at(beside), Ground::SEA);
        assert!((land.at(top).height - 3000.0).abs() < 1e-6);
        // What rises may come from elsewhere: only its mountains count.
        let land = tops.land(&flood, ELSE, false).unwrap();
        assert!((land.at(top).height - 3000.0).abs() < 1e-6);
        assert!((land.at(beside).wet - 1.0).abs() < 1e-9);

        // A hole in it does not matter to the weather, another planet does.
        globe
            .changes
            .lock()
            .push(Region::around(DVec3::X, DVec3::ONE));
        assert!(tops.are_of(&look(Vec::new())));
        globe.changes.lock().push(Region::EVERYWHERE);
        assert!(!tops.are_of(&look(Vec::new())));
    }

    #[test]
    fn a_planet_that_is_being_made_is_waited_for() {
        let source: Arc<dyn SolidSource> = Arc::new(Globe::default());
        let mut planets = Planets::default();
        planets.look_at([source].into_iter(), &liquids(Vec::new()));
        assert!(matches!(planets.under(MIDDLE, RADIUS), Below::Coming));
        assert!(matches!(planets.under(DVec3::ZERO, RADIUS), Below::Nothing));
    }
}
