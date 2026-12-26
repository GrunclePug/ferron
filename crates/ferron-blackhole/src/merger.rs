//! Two black holes that spiral in and merge: their orbit, the hole that is left, and the
//! gravitational wave.
//!
//! The orbit follows from the equations of motion after Newton (Kidder 1995): with the first and
//! second correction, the coupling of the spins to the orbit and to each other, and the loss of
//! energy to gravitational waves. Kidder's are used because they are short. Combi and Ressler
//! (2024) go two orders further, which matters for the exact time of a merger and not for how one
//! looks.
//!
//! At a separation of three masses the formulas end. From there on both holes become the one that is
//! left, whose mass and spin come from fits to simulations. Units are G = c = 1, and the mass of both
//! holes together at the start is 1.

use glam::{DVec2, DVec3};

use crate::kerr::r_isco;
use crate::pair::{Disk, Hole, closest};

/// Two holes at the start.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Start {
    /// Mass of the lighter hole over that of the heavier one, from 0.1 to 1.
    pub ratio: f64,
    /// Spin of the heavier and of the lighter hole, each over the square of its mass. They circle
    /// around `z`.
    pub spins: [DVec3; 2],
    /// Distance between them, from 6 to 30.
    pub apart: f64,
}

/// Holes that can't be followed.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
pub enum MergerError {
    #[error("the ratio of the masses is {0}, and has to be from 0.1 to 1")]
    Ratio(f64),
    #[error("a hole spins with {0}, and at most 0.95 works")]
    Spin(f64),
    #[error("the holes start {0} apart, and it has to be from 6 to 30")]
    Apart(f64),
}

/// Where the formulas for the orbit end.
pub const CONTACT: f64 = 3.0;
/// How long both holes take to become one, before and after the middle.
pub const JOINING: f64 = 4.0;
/// Time between two rows of the history.
pub const STEP: f64 = 0.25;
/// How long before the start the history begins: light that arrives then left long ago.
const BEFORE: f64 = 400.0;
/// How long the wave is followed after the merger.
const AFTER: f64 = 150.0;

/// The separation, how it changes, and the spins of both holes, each in units of the square of all
/// mass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Orbit {
    pub apart: DVec3,
    pub speed: DVec3,
    pub spins: [DVec3; 2],
}

/// Which parts of the equations of motion are used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Loss {
    /// Nothing is lost, so the energy stays the same.
    None,
    Waves,
}

/// The two masses, which add up to 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Masses(pub [f64; 2]);

impl Masses {
    pub fn new(ratio: f64) -> Self {
        Self([1.0 / (1.0 + ratio), ratio / (1.0 + ratio)])
    }

    /// Their product, `η`.
    pub fn eta(self) -> f64 {
        self.0[0] * self.0[1]
    }

    /// `(2S + δm Δ, 7S + 3 δm Δ, 3S + δm Δ)` of Kidder's equation 2.2c.
    fn spin_sums(self, spins: [DVec3; 2]) -> [DVec3; 3] {
        let [heavy, light] = self.0;
        let sum = spins[0] + spins[1];
        let uneven = (spins[1] / light - spins[0] / heavy) * (heavy - light);
        [
            sum * 2.0 + uneven,
            sum * 7.0 + uneven * 3.0,
            sum * 3.0 + uneven,
        ]
    }

    /// How the speed changes: Kidder (1995), equations 2.2.
    pub fn pull(self, orbit: &Orbit, loss: Loss) -> DVec3 {
        let eta = self.eta();
        let r = orbit.apart.length();
        let (n, v, near) = (orbit.apart / r, orbit.speed, 1.0 / r);
        let (vv, out) = (v.length_squared(), n.dot(v));
        let oo = out * out;
        let first = n * ((1.0 + 3.0 * eta) * vv - 2.0 * (2.0 + eta) * near - 1.5 * eta * oo)
            - v * (2.0 * (2.0 - eta) * out);
        let second = n
            * (0.75 * (12.0 + 29.0 * eta) * near * near
                + eta * (3.0 - 4.0 * eta) * vv * vv
                + 1.875 * eta * (1.0 - 3.0 * eta) * oo * oo
                - 1.5 * eta * (3.0 - 4.0 * eta) * vv * oo
                - 0.5 * eta * (13.0 - 4.0 * eta) * near * vv
                - (2.0 + 25.0 * eta + 2.0 * eta * eta) * near * oo)
            - v * (0.5
                * out
                * (eta * (15.0 + 4.0 * eta) * vv
                    - (4.0 + 41.0 * eta + 8.0 * eta * eta) * near
                    - 3.0 * eta * (3.0 + 2.0 * eta) * oo));
        let mut pull = -(n + first + second) * (near * near);

        let [two, seven, three] = self.spin_sums(orbit.spins);
        let turn = n * (6.0 * n.cross(v).dot(two)) - v.cross(seven) + n.cross(three) * (3.0 * out);
        pull += turn * (near * near * near);
        let [one, other] = orbit.spins;
        let (along, across) = (n.dot(one), n.dot(other));
        let tide = n * (one.dot(other) - 5.0 * along * across) + one * across + other * along;
        pull -= tide * (3.0 / eta * near * near * near * near);

        if loss == Loss::Waves {
            let brake = n * (out * (18.0 * vv + near / 1.5 - 25.0 * oo))
                - v * (6.0 * vv - 2.0 * near - 15.0 * oo);
            pull += brake * (1.6 * eta * near * near * near);
        }
        pull
    }

    /// How both spins turn: Kidder (1995), equations 2.4.
    pub fn precession(self, orbit: &Orbit) -> [DVec3; 2] {
        let r = orbit.apart.length();
        let n = orbit.apart / r;
        let round = orbit.apart.cross(orbit.speed) * self.eta();
        let [one, other] = orbit.spins;
        let [heavy, light] = self.0;
        let turn = |own: DVec3, other: DVec3, ratio: f64| {
            (round * (2.0 + 1.5 * ratio) - other + n * (3.0 * n.dot(other))).cross(own)
                / (r * r * r)
        };
        [
            turn(one, other, light / heavy),
            turn(other, one, heavy / light),
        ]
    }

    /// The energy that stays the same without waves: Kidder (1995), equations 2.7.
    pub fn energy(self, orbit: &Orbit) -> f64 {
        let eta = self.eta();
        let r = orbit.apart.length();
        let (n, v, near) = (orbit.apart / r, orbit.speed, 1.0 / r);
        let (vv, out) = (v.length_squared(), n.dot(v));
        let oo = out * out;
        let first = 0.375 * (1.0 - 3.0 * eta) * vv * vv
            + 0.5 * (3.0 + eta) * vv * near
            + 0.5 * eta * near * oo
            + 0.5 * near * near;
        let second = 0.3125 * (1.0 - 7.0 * eta + 13.0 * eta * eta) * vv * vv * vv
            - 0.375 * eta * (1.0 - 3.0 * eta) * near * oo * oo
            + 0.125 * (21.0 - 23.0 * eta - 27.0 * eta * eta) * near * vv * vv
            + 0.125 * (14.0 - 55.0 * eta + 4.0 * eta * eta) * near * near * vv
            + 0.25 * eta * (1.0 - 15.0 * eta) * near * vv * oo
            - 0.25 * (2.0 + 15.0 * eta) * near * near * near
            + 0.125 * (4.0 + 69.0 * eta + 12.0 * eta * eta) * near * near * oo;
        let [one, other] = orbit.spins;
        let [heavy, light] = self.0;
        let uneven = (other / light - one / heavy) * (heavy - light);
        let round = orbit.apart.cross(v) * eta;
        let cube = near * near * near;
        let spins = round.dot(one + other + uneven) * cube
            + (3.0 * n.dot(one) * n.dot(other) - one.dot(other)) * cube;
        eta * (0.5 * vv - near + first + second) + spins
    }

    /// One step in time of the classical method by Runge and Kutta.
    pub fn step(self, orbit: &Orbit, step: f64, loss: Loss) -> Orbit {
        let rates = |at: &Orbit| Orbit {
            apart: at.speed,
            speed: self.pull(at, loss),
            spins: self.precession(at),
        };
        let moved = |rate: &Orbit, part: f64| Orbit {
            apart: orbit.apart + rate.apart * part,
            speed: orbit.speed + rate.speed * part,
            spins: [0, 1].map(|index| orbit.spins[index] + rate.spins[index] * part),
        };
        let one = rates(orbit);
        let two = rates(&moved(&one, 0.5 * step));
        let three = rates(&moved(&two, 0.5 * step));
        let four = rates(&moved(&three, step));
        let mean = |part: fn(&Orbit) -> DVec3| {
            (part(&one) + (part(&two) + part(&three)) * 2.0 + part(&four)) / 6.0
        };
        moved(
            &Orbit {
                apart: mean(|at| at.apart),
                speed: mean(|at| at.speed),
                spins: [mean(|at| at.spins[0]), mean(|at| at.spins[1])],
            },
            step,
        )
    }

    /// An orbit that is as round as it can be, around `z`.
    pub fn round(self, apart: f64, spins: [DVec3; 2]) -> Orbit {
        let mut orbit = Orbit {
            apart: DVec3::X * apart,
            speed: DVec3::Y / libm::sqrt(apart),
            spins: [0, 1].map(|index| spins[index] * (self.0[index] * self.0[index])),
        };
        for _ in 0..40 {
            // Such that the pull is just what it takes to go around.
            let pull = -self.pull(&orbit, Loss::None).x;
            orbit.speed.y = 0.5 * (orbit.speed.y + libm::sqrt((pull * apart).max(0.0)));
        }
        // How fast such an orbit shrinks (Peters 1964).
        orbit.speed.x = -12.8 * self.eta() / (apart * apart * apart);
        orbit
    }
}

/// The hole that is left.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Remnant {
    /// Against that of both holes at the start. The rest has left as waves.
    pub mass: f64,
    /// Over the square of its mass.
    pub spin: DVec3,
}

impl Remnant {
    /// From the last orbit before the merger, by fits to simulations: mass by Barausse, Morozova and
    /// Rezzolla (2012), spin by Barausse and Rezzolla (2009), both as given by Gerosa and Kesden
    /// (2016). They also have fits for the push that the hole gets. That is at most 1.7 % of the
    /// speed of light, and left out here.
    pub fn new(masses: Masses, orbit: &Orbit) -> Self {
        let [heavy, light] = masses.0;
        let (q, eta) = (light / heavy, masses.eta());
        let axis = orbit.apart.cross(orbit.speed).normalize();
        let sum = orbit.spins[0] + orbit.spins[1];
        let along = sum.dot(axis).clamp(-1.0, 1.0);
        let lost = 1.0 - libm::sqrt(1.0 - 2.0 / (3.0 * r_isco(along)));
        let mass = 1.0
            - eta * (1.0 - 4.0 * eta) * lost
            - 16.0 * eta * eta * (0.04827 + 4.0 * 0.01707 * along * (along + 1.0));
        let both = 1.0 + q * q;
        let square = (1.0 + q) * (1.0 + q);
        let round = 2.0 * libm::sqrt(3.0) - 3.51712 * eta + 2.5763 * eta * eta
            - 0.1229 * square * square / (both * both) * sum.length_squared()
            + (0.4537 * eta - 2.8904 + 2.0) * square / both * along;
        Self {
            mass,
            spin: (sum + axis * (eta * round)).clamp_length_max(0.998),
        }
    }

    /// How the hole rings: how fast the slowest wave with two arms turns, and how long it takes to
    /// lose all but 1/e of its height (Berti, Cardoso and Will 2006, table 8).
    pub fn ringing(&self) -> (f64, f64) {
        let left = 1.0 - self.spin.length();
        let omega = (1.5251 - 1.1568 * libm::pow(left, 0.1292)) / self.mass;
        let quality = 0.7 + 1.4187 * libm::pow(left, -0.499);
        (omega, 2.0 * quality / omega)
    }
}

/// Everything that happens to two holes, from long before the start until one is left.
#[derive(Debug, Clone)]
pub struct Merger {
    pub masses: Masses,
    pub remnant: Remnant,
    /// When half of the change into one hole is done. The start is at the time zero.
    pub time: f64,
    /// One row for each [`STEP`], from [`Merger::first`] on.
    orbits: Vec<Orbit>,
    first: f64,
    /// The formulas for the orbit end here, and so does the wave that follows from them.
    contact: f64,
    ringing: Ringing,
}

/// The wave after the contact: a height and an angle that go on from the orbit.
#[derive(Debug, Clone, Copy)]
struct Ringing {
    height: f64,
    angle: f64,
    /// Turns in the plane of the last orbit.
    axes: [DVec3; 2],
    /// How fast the logarithm of the height changes at the contact and in the end.
    growths: [f64; 2],
    /// The same for the angle.
    speeds: [f64; 2],
}

impl Merger {
    /// Follow two holes until they are one.
    pub fn new(start: &Start) -> Result<Self, MergerError> {
        if !(0.1..=1.0).contains(&start.ratio) {
            return Err(MergerError::Ratio(start.ratio));
        }
        for spin in start.spins.map(DVec3::length) {
            if !(0.0..=0.95).contains(&spin) {
                return Err(MergerError::Spin(spin));
            }
        }
        if !(6.0..=30.0).contains(&start.apart) {
            return Err(MergerError::Apart(start.apart));
        }
        let masses = Masses::new(start.ratio);
        let begin = masses.round(start.apart, start.spins);
        let before = (BEFORE / STEP) as usize;
        let mut orbits = Vec::with_capacity(before + 8000);
        let mut orbit = begin;
        for _ in 0..before {
            orbit = masses.step(&orbit, -STEP, Loss::Waves);
            orbits.push(orbit);
        }
        orbits.reverse();
        orbit = begin;
        while orbit.apart.length() > CONTACT {
            orbits.push(orbit);
            orbit = masses.step(&orbit, STEP, Loss::Waves);
        }
        // Between the last two rows.
        let last = orbits[orbits.len() - 1];
        let (far, near) = (last.apart.length(), orbit.apart.length());
        let part = (far - CONTACT) / (far - near);
        let contact = (orbits.len() - 1 - before) as f64 * STEP + part * STEP;
        let touching = masses.step(&last, part * STEP, Loss::Waves);
        let remnant = Remnant::new(masses, &touching);
        let ringing = Ringing::new(masses, &last, &touching, part * STEP, &remnant);

        // Both go on around each other and come together while they turn into one.
        let axis = touching.apart.cross(touching.speed).normalize();
        let omega = touching.apart.cross(touching.speed).length() / (CONTACT * CONTACT);
        let inwards = touching.speed.dot(touching.apart) / CONTACT;
        let ahead = axis.cross(touching.apart / CONTACT);
        let place = |time: f64| {
            let after = time - contact;
            let (sin, cos) = libm::sincos(omega * after);
            let radius = CONTACT * libm::exp(inwards * after / CONTACT) * (1.0 - blend(after));
            (touching.apart / CONTACT * cos + ahead * sin) * radius
        };
        while (orbits.len() - before) as f64 * STEP < contact + 2.0 * JOINING + 2.0 * STEP {
            let time = (orbits.len() - before) as f64 * STEP;
            let side = 1e-3;
            orbits.push(Orbit {
                apart: place(time),
                speed: (place(time + side) - place(time - side)) / (2.0 * side),
                spins: touching.spins,
            });
        }
        Ok(Self {
            masses,
            remnant,
            time: contact + JOINING,
            orbits,
            first: -BEFORE,
            contact,
            ringing,
        })
    }

    /// When the history begins.
    pub fn first(&self) -> f64 {
        self.first
    }

    /// When nothing is left to see: the holes are one, and the wave is gone.
    pub fn last(&self) -> f64 {
        self.contact + AFTER
    }

    /// How many rows of [`STEP`] the holes have. After those nothing changes any more.
    pub fn rows(&self) -> usize {
        self.orbits.len()
    }

    /// How much of the change into one hole is done, from 0 to 1.
    pub fn joined(&self, time: f64) -> f64 {
        blend(time - self.contact)
    }

    /// The separation and the speed at a time.
    pub fn orbit(&self, time: f64) -> Orbit {
        let row = ((time - self.first) / STEP).clamp(0.0, (self.orbits.len() - 1) as f64);
        let index = (row as usize).min(self.orbits.len() - 2);
        let (one, two) = (&self.orbits[index], &self.orbits[index + 1]);
        let t = row - index as f64;
        // The curve with the right speeds at both ends.
        let (a, b) = (one.speed * STEP, two.speed * STEP);
        let apart = two.apart - one.apart;
        let bend = a + b - apart * 2.0;
        let lean = apart * 3.0 - a * 2.0 - b;
        Orbit {
            apart: one.apart + (a + (lean + bend * t) * t) * t,
            speed: (a + (lean * 2.0 + bend * (3.0 * t)) * t) / STEP,
            spins: [0, 1].map(|index| one.spins[index].lerp(two.spins[index], t)),
        }
    }

    /// Both holes at a time. After the merger they are two halves of one, at the same place.
    pub fn holes(&self, time: f64) -> [Hole; 2] {
        let orbit = self.orbit(time);
        let joined = self.joined(time);
        let left = self.remnant.spin * self.remnant.mass;
        let end = closest(self.remnant.mass, left);
        [0, 1].map(|index| {
            let mass = self.masses.0[index];
            let share = [self.masses.0[1], -self.masses.0[0]][index];
            let spin = orbit.spins[index] / mass;
            let near = closest(mass, spin);
            Hole {
                mass: mass + (0.5 * self.remnant.mass - mass) * joined,
                spin: spin + (left - spin) * joined,
                place: orbit.apart * share,
                speed: orbit.speed * share,
                closest: near + (end - near) * joined,
            }
        })
    }

    /// A flat disk around each hole at a time, chosen and not computed: it reaches out to three
    /// quarters of the room that the pull of the other hole leaves (Eggleton 1983), lies across the
    /// spin of its hole and turns with it. When that room gets smaller than the last stable orbit,
    /// the disk is gone.
    pub fn disks(&self, time: f64) -> [Disk; 2] {
        let orbit = self.orbit(time);
        let axis = orbit.apart.cross(orbit.speed).try_normalize();
        let room = orbit.apart.length() * (1.0 - self.joined(time));
        let holes = self.holes(time);
        [0, 1].map(|index| {
            let (hole, masses) = (&holes[index], self.masses.0);
            let third = libm::cbrt(masses[index] / masses[1 - index]);
            let square = third * third;
            let part = 0.49 * square / (0.6 * square + libm::log1p(third));
            let spin = hole.spin / hole.mass;
            Disk {
                // In the plane of the orbit if the hole hardly spins.
                axis: (spin + axis.unwrap_or(DVec3::Z) * 0.01).normalize(),
                inner: hole.mass * r_isco(spin.length().min(1.0)),
                outer: 0.75 * part * room,
            }
        })
    }

    /// The gravitational wave for somebody far away in the direction `to`, times their distance, as
    /// it leaves at a time: how much it stretches along `right`, and along the way between `right`
    /// and up.
    ///
    /// From the changing quadrupole of the orbit. After the contact a smooth curve joins it to the
    /// ringing of the hole that is left: only the ringing is right there, and not the way to it.
    pub fn wave(&self, time: f64, to: DVec3, right: DVec3) -> DVec2 {
        let ([one, two], height, angle) = if time < self.contact {
            arms(self.masses, &self.orbit(time))
        } else {
            self.ringing.at(time - self.contact)
        };
        // The part with two arms, seen from the side.
        let up = to.cross(right);
        let on = |way: DVec3| DVec2::new(one.dot(way), two.dot(way));
        let (across, above) = (on(right), on(up));
        let square = |a: DVec2, b: DVec2| DVec2::new(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
        let plus = (square(across, across) - square(above, above)) * 0.5;
        let cross = square(across, above);
        let (sin, cos) = libm::sincos(angle);
        let turn = DVec2::new(cos, sin);
        DVec2::new(plus.dot(turn), cross.dot(turn)) * height
    }
}

/// From 0 to 1 while both holes become one: Combi and Ressler (2024), appendix B.
fn blend(after: f64) -> f64 {
    let part = after / JOINING;
    let low = |t: f64| if t > 0.0 { libm::exp(-1.0 / t) } else { 0.0 };
    let (up, down) = (low(0.5 * part), low(1.0 - 0.5 * part));
    if part >= 2.0 { 1.0 } else { up / (up + down) }
}

/// The part of the wave of an orbit that has two arms: two axes in its plane, and its height and
/// angle there.
fn arms(masses: Masses, orbit: &Orbit) -> ([DVec3; 2], f64, f64) {
    let r = orbit.apart.length();
    let axis = orbit.apart.cross(orbit.speed).normalize();
    let one = axis.any_orthonormal_vector();
    // Axes that turn as little as they can with the plane.
    let one = (DVec3::X - axis * axis.x).try_normalize().unwrap_or(one);
    let two = axis.cross(one);
    let on = |way: DVec3| DVec2::new(way.dot(one), way.dot(two));
    let (place, speed) = (on(orbit.apart), on(orbit.speed));
    // Twice the second change of the quadrupole, η x x.
    let part = |a: f64, b: f64, x: f64, y: f64| 4.0 * masses.eta() * (a * b - x * y / (r * r * r));
    let xx = part(speed.x, speed.x, place.x, place.x);
    let yy = part(speed.y, speed.y, place.y, place.y);
    let xy = part(speed.x, speed.y, place.x, place.y);
    let turned = DVec2::new(0.5 * (xx - yy), xy);
    ([one, two], turned.length(), libm::atan2(turned.y, turned.x))
}

impl Ringing {
    fn new(masses: Masses, before: &Orbit, touching: &Orbit, gap: f64, remnant: &Remnant) -> Self {
        let (_, old, was) = arms(masses, before);
        let (axes, height, angle) = arms(masses, touching);
        let turned = angle - was;
        let turned = turned - std::f64::consts::TAU * (turned / std::f64::consts::TAU).round();
        let (omega, lasts) = remnant.ringing();
        let gap = gap.max(1e-9);
        Self {
            height,
            angle,
            axes,
            growths: [libm::log(height / old) / gap, -1.0 / lasts],
            speeds: [turned / gap, omega],
        }
    }

    fn at(&self, after: f64) -> ([DVec3; 2], f64, f64) {
        // The sum of a rate that goes from one to the other in about `time`.
        let sum = |[from, to]: [f64; 2], time: f64| {
            to * after + (from - to) * time * (1.0 - libm::exp(-after / time))
        };
        let height = self.height * libm::exp(sum(self.growths, 0.75 * CONTACT));
        (
            self.axes,
            height,
            self.angle + sum(self.speeds, 2.0 * CONTACT),
        )
    }
}
