//! Someone who walks through a place.

use ferron_bodies::dim3::rapier::parry::query::{ShapeCastOptions, contact};
use ferron_bodies::dim3::rapier::prelude::*;
use ferron_light::Eye;
use ferron_light::glam::Vec3;

use super::solids::{STEP, Solids};

/// How tall someone is, and how tall when they crouch, in metres. The eyes are 10 cm lower.
const TALL: f32 = 1.7;
const LOW: f32 = 1.0;
const EYES: f32 = 0.1;
/// Half as wide.
const WIDE: f32 = 0.24;
/// The highest step one can take.
const CLIMB: f32 = 0.36;
/// The ball that feels the ground, and how much the steepest ground that one can stand on looks up.
const SOLE: f32 = 0.14;
const STEEPEST: f32 = 0.6;
/// Metres per second: a brisk walk, a run, and crouching.
const WALK: f32 = 2.2;
const RUN: f32 = 5.0;
const CREEP: f32 = 1.0;
/// Seconds to get to about two thirds of a speed, on the ground and in the air.
const QUICK: f32 = 0.07;
const SLOW: f32 = 0.6;
/// Metres per second at the start of a jump, for 45 cm.
const JUMP: f32 = 2.97;
const GRAVITY: f32 = 9.81;
/// How far one can look up and down, in radians.
const STEEP: f32 = 1.5;

/// What someone wants to do.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Wants {
    /// From -1 to 1, ahead and to the right.
    pub ahead: f32,
    pub right: f32,
    pub run: bool,
    pub crouch: bool,
    pub jump: bool,
}

/// Someone with two feet, whose eyes one looks through.
#[derive(Debug, Clone, PartialEq)]
pub struct Person {
    /// Where the feet are.
    pub feet: Vec3,
    speed: Vec3,
    /// To the left around the vertical axis from -z, and up, in radians.
    pub turn: f32,
    pub lean: f32,
    tall: f32,
    /// Where the feet seem to be, which goes up stairs evenly.
    smooth: f32,
    stands: bool,
    fov: f32,
    start: Eye,
}

impl Person {
    /// Someone whose eyes are there. They fall to the ground if there is some space below.
    pub fn new(eye: Eye) -> Self {
        let mut person = Self {
            feet: Vec3::ZERO,
            speed: Vec3::ZERO,
            turn: 0.0,
            lean: 0.0,
            tall: TALL,
            smooth: 0.0,
            stands: false,
            fov: eye.fov,
            start: eye,
        };
        person.go(eye);
        person
    }

    /// Be somewhere else.
    pub fn go(&mut self, eye: Eye) {
        let ahead = eye.ahead.normalize_or(Vec3::NEG_Z);
        self.feet = eye.at - Vec3::Y * (TALL - EYES);
        self.smooth = self.feet.y;
        self.speed = Vec3::ZERO;
        self.turn = libm::atan2f(-ahead.x, -ahead.z);
        self.lean = libm::asinf(ahead.y.clamp(-1.0, 1.0)).clamp(-STEEP, STEEP);
        self.fov = eye.fov;
        self.tall = TALL;
    }

    /// Look further to the right and down, in radians.
    pub fn look(&mut self, right: f32, down: f32) {
        let whole = std::f32::consts::TAU;
        self.turn = (self.turn - right) % whole;
        self.lean = (self.lean - down).clamp(-STEEP, STEEP);
    }

    /// The direction one looks in.
    pub fn ahead(&self) -> Vec3 {
        let (sin, cos) = libm::sincosf(self.turn);
        let (up, flat) = libm::sincosf(self.lean);
        Vec3::new(-sin * flat, up, -cos * flat)
    }

    /// To the right.
    pub fn right(&self) -> Vec3 {
        let (sin, cos) = libm::sincosf(self.turn);
        Vec3::new(cos, 0.0, -sin)
    }

    /// What one sees.
    pub fn eye(&self) -> Eye {
        Eye {
            at: Vec3::new(self.feet.x, self.smooth + self.tall - EYES, self.feet.z),
            ahead: self.ahead(),
            up: Vec3::Y,
            fov: self.fov,
        }
    }

    /// The angle from top to bottom in radians.
    pub fn fov(&mut self) -> &mut f32 {
        &mut self.fov
    }

    /// How tall someone is now.
    pub fn tall(&self) -> f32 {
        self.tall
    }

    /// Take one step of [`STEP`] seconds.
    pub fn step(&mut self, solids: &Solids, wants: Wants) {
        let (sin, cos) = libm::sincosf(self.turn);
        let wish = Vec3::new(
            wants.right * cos - wants.ahead * sin,
            0.0,
            -wants.right * sin - wants.ahead * cos,
        )
        .clamp_length_max(1.0);
        let ways = solids.ways();
        // Down at once, but up only if there is room.
        let quick = 1.0 - libm::expf(-STEP / 0.09);
        let goal = if wants.crouch { LOW } else { TALL };
        let next = self.tall + (goal - self.tall) * quick;
        if next <= self.tall || self.has_room(&ways, next + 0.03) {
            self.tall = next;
        }
        let pace = if self.tall < (LOW + TALL) / 2.0 {
            CREEP
        } else if wants.run {
            RUN
        } else {
            WALK
        };
        let seconds = if self.stands { QUICK } else { SLOW };
        let part = 1.0 - libm::expf(-STEP / seconds);
        let wish = wish * pace;
        self.speed.x += (wish.x - self.speed.x) * part;
        self.speed.z += (wish.z - self.speed.z) * part;
        let jumps = self.stands && wants.jump;
        if jumps {
            (self.speed.y, self.stands) = (JUMP, false);
        }
        let before = self.feet;
        self.go_sideways(&ways);
        self.go_down(&ways);
        let went = self.feet - before;
        let away = self.feet.y - self.smooth;
        let part = 1.0 - libm::expf(-STEP / 0.06);
        self.smooth = if self.stands && away.abs() < 1.0 {
            self.smooth + away * part
        } else {
            // In the air the eyes go with the feet, but what is left of a step still goes evenly.
            self.smooth + went.y + (away - went.y) * part
        };
        // Out of the world.
        if self.feet.y < -40.0 || !self.feet.is_finite() {
            self.go(self.start);
        }
    }

    /// The body above the knees. What is below them can be stepped on.
    fn body(&self) -> (Pose, Capsule) {
        let high = self.tall - CLIMB;
        let at = self.feet + Vec3::Y * (CLIMB + high / 2.0);
        let at = Pose::from_translation(Vector::from_array(at.to_array()));
        (at, Capsule::new_y((high / 2.0 - WIDE).max(0.01), WIDE))
    }

    /// Go where the speed leads, and out of everything that is in the way then. One step is much shorter
    /// than a body is wide, so nobody gets through a wall.
    fn go_sideways(&mut self, ways: &QueryPipeline<'_>) {
        let before = self.feet;
        self.feet += Vec3::new(self.speed.x, 0.0, self.speed.z) * STEP;
        for _ in 0..8 {
            let (at, body) = self.body();
            let deepest = ways
                .intersect_shape(at, &body)
                .filter_map(|(_, other)| {
                    contact(&at, &body, other.position(), other.shape(), 0.0).ok()?
                })
                .min_by(|a, b| a.dist.total_cmp(&b.dist));
            let Some(touch) = deepest.filter(|touch| touch.dist < -1e-5) else {
                return;
            };
            let away = -Vec3::from_array(touch.normal1.to_array());
            if away.y < -0.7 && self.stands {
                // The ceiling is too low there.
                (self.feet.x, self.feet.z) = (before.x, before.z);
                (self.speed.x, self.speed.z) = (0.0, 0.0);
                return;
            }
            let flat = Vec3::new(away.x, 0.0, away.z);
            let part = flat.length();
            let (away, far) = if part > 0.3 {
                (flat / part, -touch.dist / part)
            } else {
                (away, -touch.dist)
            };
            self.feet += away * (far + 1e-4);
            // A wall takes the speed that leads into it.
            self.speed -= away * self.speed.dot(away).min(0.0);
        }
    }

    /// Fall, or stay on the ground, which can be a bit higher or lower than before.
    fn go_down(&mut self, ways: &QueryPipeline<'_>) {
        self.speed.y -= GRAVITY * STEP;
        let fall = self.speed.y * STEP;
        let reach = CLIMB + if self.stands { CLIMB } else { (-fall).max(0.0) };
        // Below the middle of the body, or else below some of it, at an edge.
        let from = Vector::from_array((self.feet + Vec3::Y * CLIMB).to_array());
        let ray = Ray::new(from, -Vector::Y);
        let hit = ways
            .cast_ray_and_get_normal(&ray, reach, true)
            .map(|(_, hit)| (hit.time_of_impact, hit.normal))
            .or_else(|| {
                let sole = Ball::new(SOLE);
                let from = Pose::from_translation(from + Vector::Y * SOLE);
                let options = ShapeCastOptions {
                    max_time_of_impact: reach,
                    ..Default::default()
                };
                let hit = ways.cast_shape(&from, -Vector::Y, &sole, options);
                hit.map(|(_, hit)| (hit.time_of_impact, hit.normal1))
            });
        // What is higher than a step is no ground.
        let ground = hit.filter(|(down, _)| *down > 1e-4).map(|(down, up)| {
            let up = Vec3::from_array(up.to_array());
            (self.feet.y + CLIMB - down, up * up.y.signum())
        });
        let next = self.feet.y + fall;
        match ground {
            Some((ground, up)) if self.stands || (ground >= next && self.speed.y <= 0.0) => {
                self.feet.y = ground;
                self.stands = up.y > STEEPEST;
                if self.stands {
                    self.speed.y = 0.0;
                } else {
                    // Slide down.
                    self.speed += Vec3::new(up.x, 0.0, up.z) * (GRAVITY * STEP);
                    self.speed.y = self.speed.y.max(-3.0);
                }
            }
            _ => {
                self.feet.y = next;
                self.stands = false;
            }
        }
    }

    fn has_room(&self, ways: &QueryPipeline<'_>, tall: f32) -> bool {
        // A bit above the ground, so that it doesn't count.
        let body = Capsule::new_y(((tall - 0.1) / 2.0 - WIDE).max(0.01), WIDE - 0.02);
        let at = self.feet + Vec3::Y * ((tall + 0.1) / 2.0);
        let at = Pose::from_translation(Vector::from_array(at.to_array()));
        ways.intersect_shape(at, &body).next().is_none()
    }
}

#[cfg(test)]
mod tests {
    use ferron_light::World;
    use ferron_light::craft::places::{Place, Slope, Solid};
    use ferron_light::glam::Vec2;

    use super::*;

    /// Walk ahead for some seconds.
    fn walk(person: &mut Person, solids: &Solids, wants: Wants, seconds: f32) {
        for _ in 0..(seconds / STEP) as u32 {
            person.step(solids, wants);
        }
    }

    const AHEAD: Wants = Wants {
        ahead: 1.0,
        right: 0.0,
        run: false,
        crouch: false,
        jump: false,
    };

    fn eye_at(x: f32, z: f32) -> Eye {
        Eye::towards(Vec3::new(x, 1.6, z), Vec3::new(x, 1.6, z - 9.0))
    }

    /// A floor, and what else there is.
    fn place(boxes: &[([f32; 3], [f32; 3])], slopes: Vec<Slope>) -> Solids {
        let mut place = Place::of_world(World::default(), eye_at(0.0, 0.0), 100.0);
        let floor = ([-9.0, -0.2, -9.0], [9.0, 0.0, 9.0]);
        let boxes = [&[floor], boxes].concat();
        let solid = |(a, b)| Solid::between(Vec3::from(a), Vec3::from(b));
        place.walk.solids = boxes.into_iter().map(solid).collect();
        place.walk.slopes = slopes;
        Solids::new(&place)
    }

    /// A slope up along -z.
    fn slope(low: [f32; 2], high: [f32; 2], up: f32) -> Slope {
        Slope {
            low: Vec2::from(low),
            high: Vec2::from(high),
            heights: [up, 0.0],
            along_x: false,
        }
    }

    #[test]
    fn people_climb_stairs_and_steps() {
        // A step, and stairs to a landing, with rails and walls.
        let solids = place(
            &[
                ([-9.0, 0.0, 0.0], [9.0, 0.2, 0.6]),
                ([0.3, 1.4, -5.0], [2.4, 1.6, -3.6]),
                ([0.3, 0.0, -5.0], [2.4, 1.4, -3.65]),
                ([0.3, 0.0, -5.2], [2.4, 5.0, -5.0]),
                ([0.28, 0.0, -3.6], [0.34, 2.5, -1.2]),
                ([1.36, 1.6, -3.6], [1.4, 4.1, -1.2]),
            ],
            vec![slope([0.3, -3.6], [1.36, -1.2], 1.6)],
        );
        for (wants, seconds) in [(AHEAD, 4.0), (Wants { run: true, ..AHEAD }, 2.0)] {
            let mut person = Person::new(eye_at(0.8, 2.0));
            walk(&mut person, &solids, wants, seconds);
            let feet = person.feet;
            assert!(feet.z < -4.7 && (feet.y - 1.6).abs() < 0.01, "{feet}");
            assert!((person.eye().at.y - 3.2).abs() < 0.02);
            // And down again.
            person.look(std::f32::consts::PI, 0.0);
            walk(&mut person, &solids, wants, seconds);
            let feet = person.feet;
            assert!(feet.z > 1.0 && feet.y.abs() < 0.01, "{feet}");
        }
    }

    #[test]
    fn walls_and_low_ceilings_stop_people() {
        // A wall, a table, a beam at the height of the chest, and a steep roof.
        let solids = place(
            &[
                ([-1.0, 0.0, -2.2], [1.0, 3.0, -2.0]),
                ([1.0, 0.7, -3.0], [3.0, 0.75, -2.0]),
                ([-3.0, 1.2, -2.5], [-1.0, 3.0, -2.0]),
            ],
            vec![slope([3.0, -4.0], [5.0, -2.0], 4.0)],
        );
        let run = Wants { run: true, ..AHEAD };
        let low = Wants {
            crouch: true,
            ..AHEAD
        };
        for (x, wants, far) in [
            (0.0, run, -1.76),
            (2.0, run, -1.76),
            (-2.0, run, -1.76),
            (-2.0, low, -5.0),
            (4.0, run, -2.0),
        ] {
            let mut person = Person::new(eye_at(x, 0.0));
            walk(&mut person, &solids, wants, 6.0);
            let feet = person.feet;
            let is_there = if far < -4.0 {
                feet.z < far
            } else {
                (feet.z - far).abs() < 0.35 && feet.z > -2.4
            };
            assert!(is_there && feet.y < 0.6, "{x}: {feet}");
        }
        // Along a wall, it goes on.
        let mut person = Person::new(eye_at(0.5, 0.0));
        person.look(0.6, 0.0);
        walk(&mut person, &solids, AHEAD, 1.6);
        assert!(person.feet.x > 1.3, "{}", person.feet);
    }

    #[test]
    fn people_jump_and_fall() {
        let solids = place(&[([-1.0, 0.0, -3.0], [1.0, 0.7, -1.0])], vec![]);
        let mut person = Person::new(eye_at(0.0, 0.0));
        walk(&mut person, &solids, Wants::default(), 0.5);
        let jump = Wants {
            jump: true,
            ..Wants::default()
        };
        let mut highest = 0.0_f32;
        for _ in 0..(0.5 / STEP) as u32 {
            person.step(&solids, jump);
            highest = highest.max(person.feet.y);
        }
        assert!((highest - 0.45).abs() < 0.03, "{highest}");
        // Onto a table, and off on its other side.
        walk(&mut person, &solids, Wants::default(), 0.5);
        walk(
            &mut person,
            &solids,
            Wants {
                jump: true,
                ..AHEAD
            },
            0.8,
        );
        walk(&mut person, &solids, Wants::default(), 0.8);
        let feet = person.feet;
        assert!((feet.y - 0.7).abs() < 0.01 && feet.z < -1.0, "{feet}");
        walk(&mut person, &solids, AHEAD, 3.0);
        let feet = person.feet;
        assert!(feet.y.abs() < 0.01 && feet.z < -3.0, "{feet}");
    }
}
