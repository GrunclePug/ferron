//! Following a few bodies as exactly as `f64` allows.
//!
//! The method is IAS15 (Rein and Spiegel 2015): within a step the acceleration is a polynomial of
//! time through eight points, which makes a method of order 15. The length of a step follows Pham,
//! Rein and Spiegel 2024.

use ferron_core::Dim;
use thiserror::Error;

use crate::forces::{Forces, Places};
use crate::radau::{GAPS, POINTS, POWERS, PRODUCTS};

/// Coefficients of the polynomial, for the powers 1 to 7 of time.
const TERMS: usize = 7;
/// Steps get longer or shorter by at most this factor.
const MOST_CHANGE: f64 = 4.0;
/// How long a step is, compared to the time in which the forces change: the seventh root of
/// 5040e-9, for the precision that the authors recommend. A circle takes 36 steps.
const STEP: f64 = 0.175_067_029_321_9;

/// A mass at a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body<D: Dim> {
    /// With 0 it feels the others without pulling on them.
    pub mass: f64,
    pub place: D::DVec,
    pub velocity: D::DVec,
}

impl<D: Dim> Default for Body<D> {
    /// No mass, at rest in the middle.
    fn default() -> Self {
        Self {
            mass: 0.0,
            place: D::DVec::default(),
            velocity: D::DVec::default(),
        }
    }
}

/// Why [`Orbits`] can't go on.
#[derive(Clone, Copy, Debug, Error, PartialEq)]
pub enum OrbitsError {
    /// Two bodies came so close to each other that a step no longer moves the time.
    #[error("two bodies collide at time {0}")]
    Collision(f64),
}

/// A few bodies that attract each other, in any units.
///
/// The error of the energy stays close to the limit of `f64` for millions of orbits, also when
/// they are very long or bodies almost hit each other. The work grows with the square of the
/// number of bodies.
#[derive(Clone, Debug)]
pub struct Orbits<D: Dim> {
    gravity: f64,
    forces: Forces,
    motion: Motion<D>,
    time: Sum,
    /// How long the next step should be.
    next: f64,
    last: Step<D>,
}

/// Where bodies are and how fast, with what got lost when these were rounded.
#[derive(Clone, Debug)]
struct Motion<D: Dim> {
    places: Vec<D::DVec>,
    places_rest: Vec<D::DVec>,
    velocities: Vec<D::DVec>,
    velocities_rest: Vec<D::DVec>,
}

impl<D: Dim> Motion<D> {
    fn exact_places(&self) -> Places<'_, D> {
        Places {
            from: &self.places,
            moved: &self.places_rest,
        }
    }
}

/// A number, with what got lost when it was rounded.
#[derive(Clone, Copy, Debug, Default)]
struct Sum {
    value: f64,
    rest: f64,
}

impl Sum {
    fn add(&mut self, change: f64) {
        (self.value, self.rest) = add(self.value, self.rest + change);
    }
}

/// The sum of two numbers and what is lost by rounding it, if `small` is the smaller one.
fn add(large: f64, small: f64) -> (f64, f64) {
    let sum = large + small;
    // Either could be the larger one, near 0.
    let back = sum - large;
    (sum, (large - (sum - back)) + (small - back))
}

/// A step, as polynomials over its time from 0 to 1.
#[derive(Clone, Debug)]
struct Step<D: Dim> {
    start: Motion<D>,
    start_time: f64,
    /// Below 0 when time runs backwards.
    length: f64,
    accelerations: Vec<D::DVec>,
    /// What to add to the acceleration for each power of time.
    terms: Vec<[D::DVec; TERMS]>,
    /// The terms that the step before led to expect.
    forecast: Vec<[D::DVec; TERMS]>,
}

impl<D: Dim> Step<D> {
    /// How far a body has moved after a part of the step.
    fn moved(&self, body: usize, part: f64) -> D::DVec {
        let time = part * self.length;
        let mut sum = D::DVec::default();
        for (k, term) in self.terms[body].iter().enumerate().rev() {
            // Integrated twice, the power k + 1 is divided by this.
            let divisor = ((k + 2) * (k + 3)) as f64;
            sum = (sum + *term * (1.0 / divisor)) * part;
        }
        let bent = self.accelerations[body] * 0.5 + sum;
        (self.start.velocities[body] + bent * time) * time + self.start.velocities_rest[body] * time
    }

    /// How much faster a body is after a part of the step.
    fn sped_up(&self, body: usize, part: f64) -> D::DVec {
        let mut sum = D::DVec::default();
        for (k, term) in self.terms[body].iter().enumerate().rev() {
            sum = (sum + *term * (1.0 / (k + 2) as f64)) * part;
        }
        (self.accelerations[body] + sum) * (part * self.length)
    }

    /// The longest step that follows the forces well, from how they change at the end. Infinite
    /// without any forces.
    ///
    /// The rule of Pham, Rein and Spiegel gives 0 where the force on a body passes through 0, as
    /// it does between two equal masses. An older one (Aarseth 1985) looks at one more derivative
    /// and doesn't. Half of that is less than the other rule all along any orbit around one body,
    /// so it only counts where it is needed.
    fn good_length(&self) -> f64 {
        let mut shortest = f64::INFINITY;
        for (start, terms) in self.accelerations.iter().zip(&self.terms) {
            let mut now = *start;
            // How fast the acceleration changes, how fast that does, and once more.
            let mut changes = [D::DVec::default(); 3];
            for (k, term) in terms.iter().enumerate() {
                now += *term;
                let mut factor = 1.0;
                for (n, change) in changes.iter_mut().enumerate() {
                    factor *= (k + 1) as f64 - n as f64;
                    *change += *term * factor;
                }
            }
            let size = D::dot(now, now);
            let [jerk, snap, crackle] = changes.map(|change| D::dot(change, change));
            if size + jerk + snap == 0.0 {
                continue;
            }
            let bend = jerk + (size * snap).sqrt();
            let new = 2.0 * size / bend;
            let old = 0.25 * bend / ((jerk * crackle).sqrt() + snap);
            let time = new.max(old);
            if time.is_nan() {
                return 0.0;
            }
            shortest = shortest.min(time);
        }
        STEP * shortest.sqrt() * self.length.abs()
    }

    /// The terms of the next step, `ratio` times as long as this one, if the polynomials just go
    /// on.
    fn forecast(&self, ratio: f64) -> Vec<[D::DVec; TERMS]> {
        let shift = |terms: &[D::DVec; TERMS]| {
            let mut scale = 1.0;
            std::array::from_fn(|j| {
                scale *= ratio;
                let mut sum = D::DVec::default();
                let mut choose = 1.0;
                for (i, term) in terms.iter().enumerate().skip(j) {
                    sum += *term * choose;
                    choose *= (i + 2) as f64 / (i + 1 - j) as f64;
                }
                sum * scale
            })
        };
        self.terms.iter().map(shift).collect()
    }
}

impl<D: Dim> Orbits<D> {
    /// Start at time 0. `gravity` is the constant of gravity in the units of the bodies, such as
    /// 6.6743e-11 for metres, kilograms and seconds.
    pub fn new(gravity: f64, bodies: &[Body<D>]) -> Self {
        let zero = vec![D::DVec::default(); bodies.len()];
        let motion = Motion {
            places: bodies.iter().map(|body| body.place).collect(),
            places_rest: zero.clone(),
            velocities: bodies.iter().map(|body| body.velocity).collect(),
            velocities_rest: zero.clone(),
        };
        let none = vec![[D::DVec::default(); TERMS]; bodies.len()];
        let mut orbits = Self {
            gravity,
            forces: Forces {
                pulls: bodies.iter().map(|body| gravity * body.mass).collect(),
                light_squared: None,
            },
            time: Sum::default(),
            next: 0.0,
            last: Step {
                start: motion.clone(),
                start_time: 0.0,
                length: 0.0,
                accelerations: zero,
                terms: none.clone(),
                forecast: none,
            },
            motion,
        };
        orbits.next = orbits.first_length();
        orbits
    }

    /// Count in what general relativity changes, to first order, with the speed of light in the
    /// units of the bodies. Orbits then turn slowly, like that of Mercury.
    ///
    /// The change has to be small: bodies far slower than light, and not close to a black hole.
    #[must_use]
    pub fn with_relativity(mut self, speed_of_light: f64) -> Self {
        self.forces.light_squared = Some(speed_of_light * speed_of_light);
        self
    }

    /// A step that is short enough for whichever two bodies are the first to notice each other.
    fn first_length(&self) -> f64 {
        let mut shortest = f64::INFINITY;
        for i in 1..self.motion.places.len() {
            for j in 0..i {
                let away = self.motion.places[j] - self.motion.places[i];
                let pull = self.forces.pulls[i] + self.forces.pulls[j];
                let squared = D::dot(away, away);
                shortest = shortest.min(squared * squared.sqrt() / pull);
            }
        }
        // It is checked like any other, so it only has to be roughly right.
        let length = 0.1 * STEP * shortest.sqrt();
        if length.is_finite() { length } else { 1.0 }
    }

    pub fn time(&self) -> f64 {
        self.time.value
    }

    /// Where the bodies are now, in the order they were given.
    pub fn bodies(&self) -> Vec<Body<D>> {
        let motion = &self.motion;
        self.with_masses(
            motion
                .places
                .iter()
                .copied()
                .zip(motion.velocities.iter().copied()),
        )
    }

    fn with_masses(&self, motion: impl Iterator<Item = (D::DVec, D::DVec)>) -> Vec<Body<D>> {
        self.forces
            .pulls
            .iter()
            .zip(motion)
            .map(|(pull, (place, velocity))| Body {
                mass: if *pull == 0.0 {
                    0.0
                } else {
                    pull / self.gravity
                },
                place,
                velocity,
            })
            .collect()
    }

    /// The energy of all bodies. With relativity it has the terms that belong to it.
    pub fn energy(&self) -> f64 {
        let motion = &self.motion;
        self.forces
            .energy::<D>(motion.exact_places(), &motion.velocities)
            / self.gravity
    }

    /// Go to a time, which can also be in the past, and stop there exactly.
    ///
    /// After an error the bodies are where they were after the last good step.
    pub fn advance_to(&mut self, time: f64) -> Result<(), OrbitsError> {
        loop {
            let left = (time - self.time.value) - self.time.rest;
            if left == 0.0 || self.time.value == time {
                return Ok(());
            }
            let wanted = self.next;
            // Rather two shorter steps at the end than a tiny one.
            let length = if left.abs() <= wanted {
                left.abs()
            } else if left.abs() < 2.0 * wanted {
                0.5 * left.abs()
            } else {
                wanted
            };
            let taken = self.take(length.copysign(left))?;
            if taken == left {
                self.time = Sum {
                    value: time,
                    rest: 0.0,
                };
            }
            // Don't let the short ones at the end slow down what comes after.
            if taken.abs() == length && length < wanted {
                self.next = self.next.max(wanted.min(length * MOST_CHANGE));
            }
        }
    }

    /// Take one step forward, as long as it can be.
    pub fn step(&mut self) -> Result<(), OrbitsError> {
        self.take(self.next).map(|_| ())
    }

    /// Where the bodies were at a time within the last step.
    ///
    /// Together with [`Orbits::step`] this is the fastest way to many moments in between. They are a
    /// little less exact than the ends of the step. Times outside of it give one of its ends.
    pub fn look_back(&self, time: f64) -> Vec<Body<D>> {
        let step = &self.last;
        if step.length == 0.0 {
            return self.bodies();
        }
        let part = ((time - step.start_time) / step.length).clamp(0.0, 1.0);
        let start = &step.start;
        self.with_masses((0..start.places.len()).map(|i| {
            (
                start.places[i] + step.moved(i, part),
                start.velocities[i] + step.sped_up(i, part),
            )
        }))
    }

    /// Take a step of at most the given length, and say how long it was.
    fn take(&mut self, mut length: f64) -> Result<f64, OrbitsError> {
        let mut accelerations = vec![D::DVec::default(); self.motion.places.len()];
        self.forces.accelerate::<D>(
            self.motion.exact_places(),
            &self.motion.velocities,
            &mut accelerations,
        );
        loop {
            if self.time.value + length == self.time.value {
                return Err(OrbitsError::Collision(self.time.value));
            }
            let ratio = length / self.last.length;
            let mut terms = vec![[D::DVec::default(); TERMS]; accelerations.len()];
            let mut forecast = terms.clone();
            // For a far longer step, rounding errors would grow with the seventh power.
            if ratio.abs() <= MOST_CHANGE {
                forecast = self.last.forecast(ratio);
                for (i, terms) in terms.iter_mut().enumerate() {
                    let mut scale = 1.0;
                    for (j, term) in terms.iter_mut().enumerate() {
                        scale *= ratio;
                        // The last forecast was off by a similar amount.
                        let off = self.last.terms[i][j] - self.last.forecast[i][j];
                        *term = forecast[i][j] + off * scale;
                    }
                }
            }
            let mut step = Step {
                start: self.motion.clone(),
                start_time: self.time.value,
                length,
                accelerations: accelerations.clone(),
                terms,
                forecast,
            };
            self.solve(&mut step);
            let good = step.good_length();
            if good * MOST_CHANGE < length.abs() {
                length = good.max(length.abs() / 64.0).copysign(length);
                continue;
            }
            self.next = good.min(length.abs() * MOST_CHANGE);
            self.finish(step);
            return Ok(length);
        }
    }

    /// Find the polynomials for which the forces along the way are what they say.
    fn solve(&self, step: &mut Step<D>) {
        let count = step.accelerations.len();
        let mut products: Vec<[D::DVec; TERMS]> = step
            .terms
            .iter()
            .map(|terms| {
                std::array::from_fn(|k| {
                    let mut sum = D::DVec::default();
                    for (term, power) in terms.iter().zip(&POWERS).skip(k) {
                        sum += *term * power[k];
                    }
                    sum
                })
            })
            .collect();
        let mut moved = step.start.places_rest.clone();
        let mut velocities = step.start.velocities.clone();
        let mut forces = step.accelerations.clone();
        let mut last_change = f64::INFINITY;
        for round in 0..12 {
            let (mut largest, mut change) = (0.0_f64, 0.0_f64);
            for (n, part) in POINTS.into_iter().enumerate() {
                for i in 0..count {
                    moved[i] = step.moved(i, part) + step.start.places_rest[i];
                    if self.forces.need_velocities() {
                        let faster = step.sped_up(i, part) + step.start.velocities_rest[i];
                        velocities[i] = step.start.velocities[i] + faster;
                    }
                }
                let places = Places {
                    from: &step.start.places,
                    moved: &moved,
                };
                self.forces
                    .accelerate::<D>(places, &velocities, &mut forces);
                for i in 0..count {
                    // Newton's divided differences.
                    let mut factor = (forces[i] - step.accelerations[i]) * (1.0 / GAPS[n][0]);
                    for k in 0..n {
                        factor = (factor - products[i][k]) * (1.0 / GAPS[n][k + 1]);
                    }
                    let new = factor - products[i][n];
                    products[i][n] = factor;
                    for (term, power) in step.terms[i].iter_mut().zip(&PRODUCTS[n]) {
                        *term += new * *power;
                    }
                    if n == TERMS - 1 {
                        for axis in 0..D::AXES {
                            largest = largest.max(forces[i][axis].abs());
                            change = change.max(new[axis].abs());
                        }
                    }
                }
            }
            // Go on until rounding is all that changes.
            let change = change / largest;
            if change.is_nan() || change < 1e-16 || (round > 1 && change >= last_change) {
                break;
            }
            last_change = change;
        }
    }

    /// Move everything to the end of a step.
    fn finish(&mut self, step: Step<D>) {
        let motion = &mut self.motion;
        for i in 0..motion.places.len() {
            let (moved, faster) = (step.moved(i, 1.0), step.sped_up(i, 1.0));
            for axis in 0..D::AXES {
                let small = motion.places_rest[i][axis] + moved[axis];
                (motion.places[i][axis], motion.places_rest[i][axis]) =
                    add(motion.places[i][axis], small);
                let small = motion.velocities_rest[i][axis] + faster[axis];
                (motion.velocities[i][axis], motion.velocities_rest[i][axis]) =
                    add(motion.velocities[i][axis], small);
            }
        }
        self.time.add(step.length);
        self.last = step;
    }
}
