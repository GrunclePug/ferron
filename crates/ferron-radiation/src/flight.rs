//! Following particles through matter, with everything that they set free.
//!
//! What happens rarely and changes much happens one at a time: hard hits on electrons, light with much
//! energy, large turns. What happens all the time and changes little is put together: the loss is
//! steady, and small turns become one, at a random place of each step (the way of PENELOPE, Baró et al.
//! 1995). Photons go from one event to the next.

use std::f64::consts::PI;

use crate::charged::{self, Deflection, Motion};
use crate::dice::{Dice, Vec3, along, cross, dot, length, turn, unit};
use crate::matter::shape_between;
use crate::photons::{self, Outcome};
use crate::{ELECTRON, Kind, LIGHT, RadiationError, Space};

/// The spectrum of light that a muon or a fast electron makes, at `elements::SHARES`: energy times number.
const FAST_SHAPE: [f64; 9] = {
    let mut shape = [0.0; 9];
    let mut i = 0;
    while i < 9 {
        let y = crate::elements::SHARES[i];
        shape[i] = 4.0 / 3.0 * (1.0 - y) + y * y;
        i += 1;
    }
    shape
};

/// A particle that starts somewhere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Particle {
    pub kind: Kind,
    /// \[m\]
    pub at: Vec3,
    /// Where it goes. Its length doesn't matter.
    pub along: Vec3,
    /// Energy of its motion \[MeV\].
    pub energy: f64,
    /// \[ns\]
    pub time: f64,
}

/// When to stop following something, and how fine to look.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cuts {
    /// Charged particles stop at this energy \[MeV\]. What they still have stays there.
    pub charged: f64,
    /// So do photons.
    pub photon: f64,
    /// Electrons that were hit are followed from this energy on \[MeV\]. Others are a part of the steady
    /// loss.
    pub hit: f64,
    /// Light from braking is followed from this energy on \[MeV\].
    pub light: f64,
    /// The largest share of its energy that a particle loses steadily in one step.
    pub loss: f64,
    /// The longest step \[m\].
    pub longest: f64,
    /// Electrons and photons with more energy than this aren't followed, but told to
    /// [`Watcher::shower`] \[MeV\]. For particles whose showers would have millions of parts.
    pub shower: f64,
}

impl Default for Cuts {
    fn default() -> Self {
        Self {
            charged: 0.05,
            photon: 0.01,
            hit: 0.1,
            light: 0.01,
            loss: 0.05,
            longest: f64::INFINITY,
            shower: f64::INFINITY,
        }
    }
}

/// A straight piece of the way of a particle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    pub kind: Kind,
    /// Counts the particles of a history.
    pub track: u32,
    /// The track that set it free. Its own for the first ones.
    pub parent: u32,
    /// Which of [`Space::bodies`] it is in.
    pub body: u32,
    pub from: Vec3,
    pub to: Vec3,
    /// When it is there \[ns\].
    pub time: [f64; 2],
    /// Its energy of motion there \[MeV\]. A photon has it until its end.
    pub energy: [f64; 2],
    /// What stays in the matter \[MeV\].
    pub kept: f64,
}

/// An electron, positron or photon that isn't followed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shower {
    pub start: Particle,
    pub body: u32,
}

/// Gets told what happens.
pub trait Watcher {
    fn step(&mut self, step: &Step);

    fn shower(&mut self, _shower: &Shower) {}
}

impl Watcher for Vec<Step> {
    fn step(&mut self, step: &Step) {
        self.push(*step);
    }
}

impl Watcher for () {
    fn step(&mut self, _step: &Step) {}
}

/// Where the energy went \[MeV\]. All of it adds up to `started`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ledger {
    /// What the particles brought, with what they set free when they end.
    pub started: f64,
    /// By body.
    pub kept: Vec<f64>,
    /// What left space.
    pub escaped: f64,
    /// What neutrinos took, and nuclei that swallow a pion.
    pub unseen: f64,
    /// What wasn't followed.
    pub showers: f64,
}

impl Ledger {
    /// What is missing.
    pub fn off(&self) -> f64 {
        self.started - self.escaped - self.unseen - self.showers - self.kept.iter().sum::<f64>()
    }

    pub fn add(&mut self, other: &Self) {
        self.started += other.started;
        self.escaped += other.escaped;
        self.unseen += other.unseen;
        self.showers += other.showers;
        self.kept.resize(self.kept.len().max(other.kept.len()), 0.0);
        for (sum, own) in self.kept.iter_mut().zip(&other.kept) {
            *sum += own;
        }
    }
}

/// Follows particles. Each history has random numbers of its own.
pub struct Flight<'a, W> {
    space: &'a Space,
    cuts: Cuts,
    dice: Dice,
    ledger: Ledger,
    waiting: Vec<(Particle, u32)>,
    tracks: u32,
    watcher: &'a mut W,
}

impl<'a, W: Watcher> Flight<'a, W> {
    /// Follow some particles and everything they set free. The same seed and history give the same.
    ///
    /// # Errors
    ///
    /// If a cut isn't positive or is beyond the tables, which begin at 1 keV.
    pub fn run(
        space: &'a Space,
        cuts: Cuts,
        particles: &[Particle],
        [seed, history]: [u64; 2],
        watcher: &'a mut W,
    ) -> Result<Ledger, RadiationError> {
        let least = [cuts.charged, cuts.photon, cuts.hit, cuts.light];
        if least.iter().any(|cut| !cut.is_finite() || *cut < 1e-3)
            || !(cuts.loss > 0.0 && cuts.loss <= 0.5)
            || cuts.longest.is_nan()
            || cuts.longest <= 0.0
            || cuts.shower.is_nan()
        {
            return Err(RadiationError::Settings(
                "cuts start at 1 keV, and a step loses up to a half",
            ));
        }
        let mut flight = Self {
            space,
            cuts,
            dice: Dice::new(seed, history),
            ledger: Ledger {
                kept: vec![0.0; space.bodies.len()],
                ..Default::default()
            },
            waiting: vec![],
            tracks: 0,
            watcher,
        };
        // The last one in is the first one out.
        for particle in particles.iter().rev() {
            let mut particle = *particle;
            if space.flat {
                particle.at[2] = 0.0;
                particle.along[2] = 0.0;
            }
            particle.along = unit(particle.along);
            if !(particle.energy > 0.0 && particle.energy.is_finite())
                || !particle
                    .along
                    .iter()
                    .chain(&particle.at)
                    .all(|v| v.is_finite())
            {
                return Err(RadiationError::Settings(
                    "a particle needs energy, a place and a direction",
                ));
            }
            flight.ledger.started += particle.energy + particle.kind.hidden();
            flight.waiting.push((particle, u32::MAX));
        }
        while let Some((particle, parent)) = flight.waiting.pop() {
            let track = flight.tracks;
            flight.tracks += 1;
            let parent = if parent == u32::MAX { track } else { parent };
            if particle.kind == Kind::Photon {
                flight.photon(particle, track, parent);
            } else {
                flight.charged(particle, track, parent);
            }
        }
        Ok(flight.ledger)
    }

    fn keep(&mut self, body: usize, energy: f64) {
        self.ledger.kept[body] += energy;
    }

    /// Something that was set free. It waits for its turn, or stays where it is if it is too weak.
    fn free(&mut self, particle: Particle, body: usize, parent: u32) {
        let Particle { kind, energy, .. } = particle;
        let light = matches!(kind, Kind::Photon | Kind::Electron | Kind::Positron);
        if light && energy > self.cuts.shower {
            self.ledger.showers += energy + kind.hidden();
            self.watcher.shower(&Shower {
                start: particle,
                body: body as u32,
            });
            return;
        }
        let least = if kind == Kind::Photon {
            self.cuts.photon
        } else {
            self.cuts.charged
        };
        if energy < least && kind.hidden() == 0.0 {
            self.keep(body, energy);
            return;
        }
        self.waiting.push((particle, parent));
    }

    fn photon(&mut self, mut photon: Particle, track: u32, parent: u32) {
        let flat = self.space.flat;
        // How much is left until something happens, in mean free paths.
        let mut left = self.dice.far();
        loop {
            let Some(body) = self.space.body_at(photon.at) else {
                self.ledger.escaped += photon.energy;
                return;
            };
            let matter = &self.space.matters[self.space.bodies[body].matter];
            let rates = matter.photon_rates(photon.energy);
            let whole: f64 = rates.iter().sum();
            let border = self.space.border(body, photon.at, photon.along);
            let far = left / whole;
            let met = far < border;
            let far = far.min(border);
            let from = photon;
            photon.at = along(photon.at, photon.along, far);
            photon.time += far / LIGHT;
            let mut step = Step {
                kind: Kind::Photon,
                track,
                parent,
                body: body as u32,
                from: from.at,
                to: photon.at,
                time: [from.time, photon.time],
                energy: [photon.energy; 2],
                kept: 0.0,
            };
            if !met {
                self.watcher.step(&step);
                left -= far * whole;
                photon.at = across(photon.at, photon.along);
                continue;
            }
            let mut choice = self.dice.roll() * whole;
            let fate = rates
                .iter()
                .position(|rate| {
                    choice -= rate;
                    choice <= 0.0
                })
                .unwrap_or(2);
            left = self.dice.far();
            let kept_before = self.ledger.kept[body];
            let mut goes_on = false;
            match photons::meet(matter, fate, photon.energy, &mut self.dice) {
                Outcome::Turned { cos } => {
                    photon.along = self.dice.turned(photon.along, cos, flat);
                    goes_on = true;
                }
                Outcome::Compton { cos, left } => {
                    let new = self.dice.turned(photon.along, cos, flat);
                    let push: Vec3 =
                        std::array::from_fn(|i| photon.energy * photon.along[i] - left * new[i]);
                    let energy = photon.energy - left;
                    let electron = Particle {
                        kind: Kind::Electron,
                        along: if length(push) > 0.0 { unit(push) } else { new },
                        energy,
                        ..photon
                    };
                    photon.along = new;
                    photon.energy = left;
                    self.free(electron, body, track);
                    if left < self.cuts.photon {
                        self.keep(body, left);
                    } else {
                        goes_on = true;
                    }
                }
                Outcome::Swallowed { bound, xray } => {
                    let energy = photon.energy - bound;
                    let cos = photons::ahead(energy, &mut self.dice);
                    let electron = Particle {
                        kind: Kind::Electron,
                        along: self.dice.turned(photon.along, cos, flat),
                        energy,
                        ..photon
                    };
                    self.free(electron, body, track);
                    let along = self.dice.direction(flat);
                    let xray = xray.min(bound);
                    self.keep(body, bound - xray);
                    if xray > 0.0 {
                        let photon = Particle {
                            along,
                            energy: xray,
                            ..photon
                        };
                        self.free(photon, body, track);
                    }
                }
                Outcome::Pair { share } => {
                    let motion = photon.energy - 2.0 * ELECTRON;
                    let parts = [
                        (Kind::Electron, share * motion),
                        (Kind::Positron, (1.0 - share) * motion),
                    ];
                    let around = 2.0 * PI * self.dice.roll();
                    for (i, (kind, energy)) in parts.into_iter().enumerate() {
                        let cos = photons::ahead(energy, &mut self.dice);
                        let side = (around + PI * i as f64) % (2.0 * PI);
                        let particle = Particle {
                            kind,
                            along: turn(photon.along, cos, side, flat),
                            energy,
                            ..photon
                        };
                        self.free(particle, body, track);
                    }
                }
            }
            step.kept = self.ledger.kept[body] - kept_before;
            self.watcher.step(&step);
            if !goes_on {
                return;
            }
        }
    }

    /// Turn a direction as the magnetic field does on a length.
    fn bend(&self, direction: Vec3, motion: Motion, far: f64) -> Vec3 {
        let strength = length(self.space.field);
        if strength == 0.0 {
            return direction;
        }
        let axis = self.space.field.map(|v| -v / strength);
        let angle = 1000.0 * LIGHT * motion.charge * strength / motion.momentum * far;
        let (sin, cos) = libm::sincos(angle);
        let side = cross(axis, direction);
        let up = dot(axis, direction) * (1.0 - cos);
        unit(std::array::from_fn(|i| {
            direction[i] * cos + side[i] * sin + axis[i] * up
        }))
    }

    fn charged(&mut self, mut p: Particle, track: u32, parent: u32) {
        let flat = self.space.flat;
        let kind = p.kind;
        let electron = matches!(kind, Kind::Electron | Kind::Positron);
        let muon = matches!(kind, Kind::Muon | Kind::AntiMuon);
        let field = length(self.space.field);
        let Cuts { hit, light, .. } = self.cuts;
        loop {
            let Some(body) = self.space.body_at(p.at) else {
                self.ledger.escaped += p.energy + kind.hidden();
                return;
            };
            let matter = &self.space.matters[self.space.bodies[body].matter];
            // Heavy particles stop where they are as slow as an electron that stops.
            let least = self.cuts.charged * if electron { 1.0 } else { 20.0 };
            if p.energy <= least {
                self.stopped(p, body, track, parent);
                return;
            }
            // What happens on the way.
            let motion = Motion::new(kind, p.energy);
            let deflection = Deflection::new(matter, motion);
            let own_light = if muon {
                let [light, others] = charged::muon_light(matter, p.energy);
                Some((light, others))
            } else {
                None
            };
            // The light of a muon comes in pieces from a thousandth of its energy on.
            let light = if muon {
                light.max(1e-3 * p.energy)
            } else {
                light
            };
            let soft = |energy: f64| {
                let mut loss = charged::soft_collisions(matter, kind, energy, hit);
                if electron {
                    loss += charged::soft_light(matter, energy, light);
                } else if muon {
                    let [own, others] = charged::muon_light(matter, energy);
                    loss += others
                        + own * shape_between(&FAST_SHAPE, 0.0, (light / energy).min(1.0), false);
                }
                loss
            };
            let steady = soft(p.energy);
            let turning = 1.0 / deflection.below(1.0);
            let apart = (0.1 * turning).min(self.cuts.loss * p.energy / steady);
            let small = deflection.where_beyond(1.0 / apart);
            let hits = charged::hard_hits(matter, kind, p.energy, hit);
            let photons = if electron {
                charged::hard_light(matter, p.energy, light)
            } else if let Some((own, _)) = own_light
                && light < p.energy
            {
                own / p.energy * shape_between(&FAST_SHAPE, light / p.energy, 1.0, true)
            } else {
                0.0
            };
            let ends = if kind == Kind::Positron {
                charged::annihilations(matter, p.energy)
            } else {
                0.0
            };
            let rates = [deflection.beyond(small), hits, photons, ends];
            let whole: f64 = rates.iter().sum();
            let drift = deflection.below(small);
            let mut most = (self.cuts.loss * p.energy / steady)
                .min((p.energy - 0.9 * least) / steady)
                .min(self.cuts.longest)
                .min(0.2 / drift.max(1e-300));
            if field > 0.0 {
                most = most.min(0.06 * motion.momentum / (1000.0 * LIGHT * field));
            }
            let far = self.dice.far() / whole;
            let happens = far < most;
            let far = far.min(most);
            // One turn for all the small ones, somewhere on the way.
            let first = self.dice.roll() * far;
            let mut reached = true;
            for (i, part) in [first, far - first].into_iter().enumerate() {
                let direction = self.bend(p.along, motion, 0.5 * part);
                let border = self.space.border(body, p.at, direction);
                let go = part.min(border);
                let start = p;
                let half = p.energy - 0.5 * go * steady;
                let lost = (go * soft(half.max(0.5 * p.energy))).min(p.energy);
                p.energy -= lost;
                p.at = along(p.at, direction, go);
                p.time += go / (LIGHT * motion.beta2.sqrt());
                p.along = self.bend(direction, motion, 0.5 * part);
                self.keep(body, lost);
                if go > 0.0 {
                    self.watcher.step(&Step {
                        kind,
                        track,
                        parent,
                        body: body as u32,
                        from: start.at,
                        to: p.at,
                        time: [start.time, p.time],
                        energy: [start.energy, p.energy],
                        kept: lost,
                    });
                }
                if border < part {
                    p.at = across(p.at, direction);
                    reached = false;
                    break;
                }
                if i == 0 {
                    let turn = (drift * far * self.dice.far()).min(2.0);
                    p.along = self.dice.turned(p.along, 1.0 - turn, flat);
                }
            }
            if !reached || !happens || p.energy <= least {
                continue;
            }
            let mut choice = self.dice.roll() * whole;
            let event = rates
                .iter()
                .position(|rate| {
                    choice -= rate;
                    choice <= 0.0
                })
                .unwrap_or(0);
            match event {
                0 => {
                    let half = deflection.choose(small, self.dice.roll());
                    // The nucleus isn't a point for hits that are this hard.
                    let kick = 4.0 * motion.momentum * motion.momentum * half;
                    let size =
                        6.1 * libm::cbrt(matter.mean_weight()) * libm::cbrt(matter.mean_weight())
                            / (197.327 * 197.327);
                    let whole = 1.0 + kick * size / 12.0;
                    if self.dice.roll() < 1.0 / (whole * whole) {
                        p.along = self.dice.turned(p.along, 1.0 - 2.0 * half, flat);
                    }
                }
                1 => {
                    if hit >= motion.hardest_hit(kind).min(p.energy) {
                        continue;
                    }
                    let dice = &mut self.dice;
                    let energy = charged::hard_hit(kind, p.energy, hit, || dice.roll());
                    self.hit(&mut p, energy, body, track);
                }
                2 => {
                    if light >= p.energy {
                        continue;
                    }
                    let dice = &mut self.dice;
                    let energy = if electron {
                        charged::hard_photon(matter, p.energy, light, || dice.roll())
                    } else {
                        loop {
                            let share = libm::exp(libm::log(light / p.energy) * dice.roll());
                            let height = 4.0 / 3.0 * (1.0 - share) + share * share;
                            if dice.roll() * 4.0 / 3.0 < height {
                                break share * p.energy;
                            }
                        }
                    };
                    // Seen from the particle it goes to all sides. A muon is slower for its energy.
                    let cos = photons::ahead(p.energy * ELECTRON / motion.mass, &mut self.dice);
                    let photon = Particle {
                        kind: Kind::Photon,
                        along: self.dice.turned(p.along, cos, flat),
                        energy,
                        ..p
                    };
                    p.energy -= energy;
                    self.free(photon, body, track);
                }
                _ => {
                    self.annihilate(p, body, track);
                    return;
                }
            }
        }
    }

    /// An electron gets `energy` from `p`.
    fn hit(&mut self, p: &mut Particle, energy: f64, body: usize, track: u32) {
        let flat = self.space.flat;
        let mass = p.kind.mass();
        let momentum = |energy: f64, mass: f64| (energy * (energy + 2.0 * mass)).sqrt();
        let before = momentum(p.energy, mass);
        let given = momentum(energy, ELECTRON);
        let cos = energy * (p.energy + mass + ELECTRON) / (before * given);
        let around = 2.0 * PI * self.dice.roll();
        let direction = turn(p.along, cos.min(1.0), around, flat);
        let rest: Vec3 = std::array::from_fn(|i| before * p.along[i] - given * direction[i]);
        let electron = Particle {
            kind: Kind::Electron,
            along: direction,
            energy,
            ..*p
        };
        p.energy -= energy;
        if length(rest) > 0.0 {
            p.along = unit(rest);
        }
        self.free(electron, body, track);
    }

    /// A positron ends together with an electron, and two photons go on.
    fn annihilate(&mut self, p: Particle, body: usize, track: u32) {
        let flat = self.space.flat;
        let whole = p.energy + 2.0 * ELECTRON;
        let photon = Particle {
            kind: Kind::Photon,
            ..p
        };
        if p.energy <= self.cuts.charged {
            let direction = self.dice.direction(flat);
            self.keep(body, p.energy);
            for side in [1.0, -1.0] {
                let photon = Particle {
                    along: direction.map(|v| side * v),
                    energy: ELECTRON,
                    ..photon
                };
                self.free(photon, body, track);
            }
            return;
        }
        // Heitler's formula, by the share of the first photon.
        let gamma = p.energy / ELECTRON + 1.0;
        let spread = 0.5 * ((gamma - 1.0) / (gamma + 1.0)).sqrt();
        let (low, high) = (0.5 - spread, 0.5 + spread);
        let square = (gamma + 1.0) * (gamma + 1.0);
        let share = loop {
            let share = low * libm::exp(libm::log(high / low) * self.dice.roll());
            let height = 1.0 + 2.0 * gamma / square - share - 1.0 / (square * share);
            if self.dice.roll() * (1.0 + 2.0 * gamma / square) < height {
                break share;
            }
        };
        let cos = (share * (gamma + 1.0) - 1.0) / (share * (gamma * gamma - 1.0).sqrt());
        let momentum = (p.energy * whole).sqrt();
        let first = self.dice.turned(p.along, cos, flat);
        let rest: Vec3 = std::array::from_fn(|i| momentum * p.along[i] - share * whole * first[i]);
        for (along, energy) in [(first, share * whole), (unit(rest), (1.0 - share) * whole)] {
            self.free(
                Particle {
                    along,
                    energy,
                    ..photon
                },
                body,
                track,
            );
        }
    }

    /// The end of a charged particle.
    fn stopped(&mut self, mut p: Particle, body: usize, track: u32, parent: u32) {
        let flat = self.space.flat;
        self.watcher.step(&Step {
            kind: p.kind,
            track,
            parent,
            body: body as u32,
            from: p.at,
            to: p.at,
            time: [p.time; 2],
            energy: [p.energy, 0.0],
            kept: p.energy,
        });
        match p.kind {
            Kind::Photon | Kind::Electron | Kind::Proton => self.keep(body, p.energy),
            Kind::Positron => self.annihilate(p, body, track),
            Kind::Muon | Kind::AntiMuon => {
                self.keep(body, p.energy);
                p.time += 2196.98 * self.dice.far();
                // Michel's spectrum of the electron, by its share of the most it can have.
                let most =
                    (p.kind.mass() * p.kind.mass() + ELECTRON * ELECTRON) / (2.0 * p.kind.mass());
                let energy = loop {
                    let x = self.dice.roll();
                    if self.dice.roll() < x * x * (3.0 - 2.0 * x) && x * most > ELECTRON {
                        break x * most - ELECTRON;
                    }
                };
                let kind = if p.kind == Kind::Muon {
                    Kind::Electron
                } else {
                    Kind::Positron
                };
                self.ledger.unseen += p.kind.hidden() - kind.hidden() - energy;
                let along = self.dice.direction(flat);
                self.free(
                    Particle {
                        kind,
                        along,
                        energy,
                        ..p
                    },
                    body,
                    track,
                );
            }
            Kind::Pion => {
                self.keep(body, p.energy);
                p.time += 26.033 * self.dice.far();
                let (pion, muon) = (p.kind.mass(), Kind::AntiMuon.mass());
                let energy = (pion - muon) * (pion - muon) / (2.0 * pion);
                self.ledger.unseen += p.kind.hidden() - Kind::AntiMuon.hidden() - energy;
                let along = self.dice.direction(flat);
                self.free(
                    Particle {
                        kind: Kind::AntiMuon,
                        along,
                        energy,
                        ..p
                    },
                    body,
                    track,
                );
            }
            // A nucleus swallows it before it can decay.
            Kind::AntiPion => {
                self.keep(body, p.energy);
                self.ledger.unseen += p.kind.hidden();
            }
        }
    }
}

/// A point just behind a border, for one that is on it.
pub(crate) fn across(at: Vec3, direction: Vec3) -> Vec3 {
    let size = at.iter().fold(1e-3, |a: f64, v| a.max(v.abs()));
    along(at, direction, 1e-11 * size + 1e-13)
}

/// Do some pieces of work on all processors. The answers are in order.
pub(crate) fn side_by_side<T: Send>(count: u64, work: impl Fn(u64) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get() as u64);
    let next = std::sync::atomic::AtomicU64::new(0);
    let own = || {
        let mut done = vec![];
        loop {
            let piece = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if piece >= count {
                return done;
            }
            done.push((piece, work(piece)));
        }
    };
    let mut all: Vec<(u64, T)> = vec![];
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.min(count)).map(|_| scope.spawn(own)).collect();
        for worker in workers {
            match worker.join() {
                Ok(done) => all.extend(done),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
    });
    all.sort_by_key(|(piece, _)| *piece);
    all.into_iter().map(|(_, answer)| answer).collect()
}

/// Follow many histories on all processors. `source` says what each begins with, from random numbers
/// that the flight itself doesn't use, and `watcher` makes what watches the next `together` histories,
/// from the number of the first one. The answers are in order, and don't depend on the number of
/// processors.
///
/// # Errors
///
/// The same as for [`Flight::run`].
pub fn histories<W: Watcher + Send>(
    space: &Space,
    cuts: Cuts,
    source: impl Fn(u64, &mut Dice) -> Vec<Particle> + Sync,
    watcher: impl Fn(u64) -> W + Sync,
    count: u64,
    together: u64,
    seed: u64,
) -> Result<Vec<(W, Ledger)>, RadiationError> {
    let together = together.max(1);
    side_by_side(count.div_ceil(together), |group| {
        let (mut watcher, mut ledger) = (watcher(group * together), Ledger::default());
        for history in group * together..((group + 1) * together).min(count) {
            let particles = source(history, &mut Dice::new(seed, 2 * history + 1));
            let own = Flight::run(space, cuts, &particles, [seed, 2 * history], &mut watcher)?;
            ledger.add(&own);
        }
        Ok((watcher, ledger))
    })
    .into_iter()
    .collect()
}
