//! PET: tracers that send out positrons, and rings of crystals that see both photons of each.
//!
//! Everything here has the full physics of [`Flight`], one decay after the other. `Pet` does the same on
//! the graphics card with what matters for the picture.

use std::f64::consts::{PI, TAU};

use crate::dice::{Dice, Vec3, along, length, sides, unit};
use crate::flight::histories;
use crate::nearby::Nearby;
use crate::{
    Body, Cuts, ELECTRON, Flight, Kind, LIGHT, Matter, Particle, RadiationError, Shape, Space,
    Step, Watcher,
};

/// The full width of a bell curve at half of its height, in standard deviations.
pub(crate) const WIDTH: f64 = 2.354_820_045;

/// How far the two photons are from flying in opposite directions, across one axis: the full width at
/// half height \[rad\]. Four times what Shibuya et al. 2007 measured in people with FDG: they give the
/// blur in the middle of a ring as a share of its diameter.
pub const APART: f64 = 4.0 * 0.00243;

/// Bins of the spectrum of positrons.
const BINS: usize = 1024;

/// A kind of atom that decays and sends out positrons.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tracer {
    pub name: &'static str,
    /// The most energy that a positron gets \[MeV\].
    pub most: f64,
    /// Protons in the nucleus that stays.
    pub left: u32,
    /// The share of decays with a positron.
    pub positrons: f64,
    /// \[s\]
    pub half_life: f64,
}

impl Tracer {
    /// Energies, shares and half-lives as in Conti and Eriksson 2016, for the strongest branch.
    pub const FLUORINE: Self = Self::new("fluorine-18", 0.634, 8, 0.969, 110.0 * 60.0);
    pub const CARBON: Self = Self::new("carbon-11", 0.960, 5, 0.998, 20.4 * 60.0);
    pub const OXYGEN: Self = Self::new("oxygen-15", 1.732, 7, 0.999, 2.0 * 60.0);
    pub const GALLIUM: Self = Self::new("gallium-68", 1.899, 30, 0.889, 67.8 * 60.0);

    const fn new(name: &'static str, most: f64, left: u32, positrons: f64, half_life: f64) -> Self {
        Self {
            name,
            most,
            left,
            positrons,
            half_life,
        }
    }

    /// How many positrons have an energy, up to a factor: the spectrum of an allowed decay, with the push
    /// of the nucleus (Fermi).
    pub fn spectrum(&self, energy: f64) -> f64 {
        if energy <= 0.0 || energy >= self.most {
            return 0.0;
        }
        let whole = energy + ELECTRON;
        let momentum = (energy * (energy + 2.0 * ELECTRON)).sqrt();
        let push = TAU * f64::from(self.left) / 137.036 * whole / momentum;
        let left = self.most - energy;
        push / (libm::exp(push) - 1.0) * momentum * whole * left * left
    }

    /// The mean energy of a positron \[MeV\].
    pub fn mean(&self) -> f64 {
        let (mut sum, mut whole) = (0.0, 0.0);
        for i in 0..BINS {
            let energy = self.most * (i as f64 + 0.5) / BINS as f64;
            let count = self.spectrum(energy);
            sum += count * energy;
            whole += count;
        }
        sum / whole
    }

    /// Choose the energy of a positron \[MeV\].
    pub fn energy(&self, dice: &mut Dice) -> f64 {
        // The spectrum has one hill, so its top is easy to find.
        let top = (1..64)
            .map(|i| self.spectrum(self.most * f64::from(i) / 64.0))
            .fold(0.0, f64::max);
        loop {
            let energy = self.most * dice.roll();
            if 1.02 * top * dice.roll() < self.spectrum(energy) {
                return energy;
            }
        }
    }

    /// From where it decays to where the positrons end, for `count` of them in an endless body \[m\].
    ///
    /// # Errors
    ///
    /// Never, unless the matter has no size.
    pub fn ways(
        &self,
        matter: &Matter,
        flat: bool,
        count: u64,
        seed: u64,
    ) -> Result<Vec<Vec3>, RadiationError> {
        // No positron of the slowest and of the fastest gets further in anything denser than water.
        let mut space = Space::new(vec![matter.clone()], vec![Body::ball(0, 0.1)])?;
        space.flat = flat;
        let source = |_, dice: &mut Dice| {
            vec![Particle {
                kind: Kind::Positron,
                at: [0.0; 3],
                along: dice.direction(flat),
                energy: self.energy(dice).max(1e-3),
                time: 0.0,
            }]
        };
        let ends = histories(&space, SLOW, source, |_| End::default(), count, 1, seed)?;
        Ok(ends.into_iter().map(|(end, _)| end.0).collect())
    }
}

/// Positrons are followed until they are slow.
const SLOW: Cuts = Cuts {
    charged: 0.02,
    photon: 0.01,
    hit: 0.02,
    light: 0.01,
    loss: 0.05,
    longest: f64::INFINITY,
    shower: f64::INFINITY,
};

/// Electrons stay where a photon hit them: in crystals they get a fraction of a millimetre far.
const PHOTONS_ONLY: Cuts = Cuts {
    charged: 1.0,
    hit: 1.0,
    ..SLOW
};

/// Where the first particle ends.
#[derive(Default)]
struct End(Vec3);

impl Watcher for End {
    fn step(&mut self, step: &Step) {
        if step.track == 0 {
            self.0 = step.to;
        }
    }
}

/// How much of a tracer is where.
#[derive(Clone, Debug, PartialEq)]
pub struct Uptake {
    pub tracer: Tracer,
    /// For each body of a space \[Bq/ml\].
    pub amounts: Vec<f64>,
}

impl Uptake {
    /// How large a body is where no later one covers it \[m³\], from many random points. In 2D it is
    /// `thick`.
    fn volume(space: &Space, nearby: &Nearby, number: usize, thick: f64) -> f64 {
        const POINTS: u32 = 1 << 16;
        let body = &space.bodies[number];
        let mut dice = Dice::new(7, number as u64);
        let seen = (0..POINTS)
            .filter(|_| {
                let point = inside(body, space.flat, &mut dice);
                space.bodies[0].contains(point) && nearby.body_at(space, point) == Some(number)
            })
            .count();
        whole(body, space.flat, thick) * seen as f64 / f64::from(POINTS)
    }

    /// Decays in a second, in all bodies together \[Bq\]. In 2D everything is a slice as `thick` as this.
    pub fn activity(&self, space: &Space, thick: f64) -> f64 {
        let own: Vec<(usize, f64)> = (0..space.bodies.len())
            .zip(self.amounts.iter().copied())
            .filter(|(_, amount)| *amount > 0.0)
            .collect();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let part = own.len().div_ceil(threads).max(1);
        let nearby = &Nearby::new(space);
        std::thread::scope(|scope| {
            let workers: Vec<_> = own
                .chunks(part)
                .map(|own| {
                    let one = |(i, amount): &(usize, f64)| {
                        1e6 * amount * Self::volume(space, nearby, *i, thick)
                    };
                    scope.spawn(move || own.iter().map(one).sum::<f64>())
                })
                .collect();
            let sums = workers.into_iter().map(|worker| match worker.join() {
                Ok(sum) => sum,
                Err(panic) => std::panic::resume_unwind(panic),
            });
            sums.sum()
        })
    }

    /// For each body that has something: the share of those before it and its own, before later bodies
    /// cover a part of it.
    pub(crate) fn shares(&self, space: &Space) -> Result<Vec<(f64, usize)>, RadiationError> {
        if self.amounts.len() != space.bodies.len()
            || self.amounts.iter().any(|v| *v < 0.0 || !v.is_finite())
        {
            return Err(RadiationError::Settings(
                "an uptake has a number for each body",
            ));
        }
        let mut sum = 0.0;
        let mut shares: Vec<(f64, usize)> = vec![];
        for (i, body) in space.bodies.iter().enumerate() {
            let own = self.amounts[i] * whole(body, space.flat, 1.0);
            if own > 0.0 {
                sum += own;
                shares.push((sum, i));
            }
        }
        if shares.is_empty() {
            return Err(RadiationError::Settings("no body has any of the tracer"));
        }
        if space.flat
            && shares
                .iter()
                .any(|(_, i)| space.bodies[*i].axes()[2][2].abs() < 1.0 - 1e-9)
        {
            return Err(RadiationError::Settings(
                "in 2D, bodies with a tracer have to stand upright",
            ));
        }
        Ok(shares.into_iter().map(|(v, i)| (v / sum, i)).collect())
    }

    /// Choose where something decays.
    fn place(&self, space: &Space, shares: &[(f64, usize)], dice: &mut Dice) -> Vec3 {
        loop {
            let choice = dice.roll();
            let own = shares.partition_point(|(sum, _)| *sum < choice);
            let body = shares[own.min(shares.len() - 1)].1;
            let place = inside(&space.bodies[body], space.flat, dice);
            // Later bodies cover it.
            if space.body_at(place) == Some(body) {
                return place;
            }
        }
    }
}

/// How large a body is \[m³\]. In 2D it is what a slice through its middle would be, and as thick as said.
fn whole(body: &Body, flat: bool, thick: f64) -> f64 {
    let [x, y, z] = body.size();
    match (body.shape, flat) {
        (Shape::Block, false) => 8.0 * x * y * z,
        (Shape::Tube, false) => TAU * x * y * z,
        (Shape::Ball, false) => 4.0 / 3.0 * PI * x * y * z,
        (Shape::Block, true) => 4.0 * x * y * thick,
        (Shape::Tube | Shape::Ball, true) => PI * x * y * thick,
    }
}

/// Any point of a body, or in 2D of the widest slice through it, at z = 0. That can be outside of it.
fn inside(body: &Body, flat: bool, dice: &mut Dice) -> Vec3 {
    let mut own = match body.shape {
        Shape::Block => [0; 3].map(|_| 2.0 * dice.roll() - 1.0),
        Shape::Ball if !flat => {
            let far = libm::cbrt(dice.roll());
            dice.direction(false).map(|v| v * far)
        }
        Shape::Ball | Shape::Tube => {
            let far = dice.roll().sqrt();
            let [x, y, _] = dice.direction(true).map(|v| v * far);
            [x, y, 2.0 * dice.roll() - 1.0]
        }
    };
    if flat {
        own[2] = 0.0;
    }
    let (axes, size) = (body.axes(), body.size());
    let mut place = (0..3).fold(body.center(), |place, i| {
        along(place, axes[i], own[i] * size[i])
    });
    if flat {
        place[2] = 0.0;
    }
    place
}

/// Crystals around the z axis, each with its end to the middle. They touch each other in flat modules,
/// and between these is nothing.
#[derive(Clone, Debug)]
pub struct Ring {
    /// How many modules are on a circle, and how many circles there are along z.
    pub modules: [u32; 2],
    /// Crystals in each module, around and along z.
    pub crystals: [u32; 2],
    /// Of a crystal: across, along z, and deep \[m\].
    pub size: [f64; 3],
    /// From the axis to the near sides of the modules \[m\].
    pub radius: f64,
    /// From the middle of a circle of modules to the next \[m\].
    pub pitch: f64,
    /// Crystals whose light is added up, around and along z. The one with the most counts as hit.
    pub block: [u32; 2],
    pub matter: Matter,
    /// How well energies are measured: the full width at half height at 511 keV, as a share.
    pub energy: f64,
    /// Energies that count \[MeV\].
    pub window: [f64; 2],
    /// How well the difference between two times is measured: the full width at half height \[ns\]. That
    /// photons are stopped at different depths comes on top of it.
    pub time: f64,
}

/// What a crystal says about a photon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub crystal: u32,
    /// As it is measured \[MeV\].
    pub energy: f64,
    /// \[ns\]
    pub time: f64,
}

/// A decay, and what came of it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pair {
    pub decay: Vec3,
    /// Where the positron met an electron.
    pub end: Vec3,
    /// Corners of the way of each photon, with the time there \[ns\].
    pub ways: [Vec<(Vec3, f64)>; 2],
    pub hits: [Option<Hit>; 2],
    /// Whether it was turned before it came to a crystal.
    pub turned: [bool; 2],
}

/// Follows one photon.
#[derive(Default)]
struct Photon {
    way: Vec<(Vec3, f64)>,
    /// Where in the crystals energy stayed, how much and when.
    left: Vec<(Vec3, f64, f64)>,
    turned: bool,
    energy: f64,
    /// Bodies of [`Ring::around`] up to this one are nothing and the modules.
    modules: u32,
}

impl Watcher for Photon {
    fn step(&mut self, step: &Step) {
        if step.track == 0 && step.kind == Kind::Photon {
            if self.way.is_empty() {
                self.way.push((step.from, step.time[0]));
            }
            // Borders between bodies aren't corners.
            let straight =
                self.way.len() > 1 && step.energy[0] == self.energy && self.left.is_empty();
            if straight {
                self.way.pop();
            }
            self.way.push((step.to, step.time[1]));
            if step.energy[0] < self.energy && self.left.is_empty() {
                self.turned = true;
            }
            self.energy = step.energy[0];
        }
        if (1..=self.modules).contains(&step.body) && step.kept > 0.0 {
            self.left.push((step.to, step.kept, step.time[1]));
        }
    }
}

impl Ring {
    /// A scanner for people, like the Biograph Vision that van Sluis et al. 2019 measured: 60,800
    /// crystals of 3.2 x 3.2 x 20 mm on 82 cm from end to end, with a sensor for each 5 x 5 of them.
    pub fn for_people() -> Self {
        Self {
            modules: [38, 8],
            crystals: [20, 10],
            size: [3.2e-3, 3.2e-3, 20e-3],
            radius: 0.41,
            pitch: 0.261 / 8.0,
            block: [5, 5],
            matter: Matter::lso(),
            energy: 0.101,
            window: [0.435, 0.585],
            // Together with the depth it is 214 ps, as measured.
            time: 0.199,
        }
    }

    /// One circle of its crystals, for 2D.
    pub fn flat(mut self) -> Self {
        self.modules[1] = 1;
        self.crystals[1] = 1;
        self.block[1] = 1;
        self.pitch = self.size[1];
        self
    }

    /// Crystals on a circle, and circles of them.
    pub fn circles(&self) -> [u32; 2] {
        std::array::from_fn(|i| self.modules[i] * self.crystals[i])
    }

    /// All crystals.
    pub fn count(&self) -> u32 {
        self.circles().iter().product()
    }

    /// From the middle to the end of the ring along z \[m\].
    pub fn half_length(&self) -> f64 {
        0.5 * f64::from(self.modules[1]) * self.pitch
    }

    /// Half of the size of a module, across and along z \[m\].
    pub(crate) fn half_module(&self) -> [f64; 2] {
        std::array::from_fn(|i| 0.5 * f64::from(self.crystals[i]) * self.size[i])
    }

    /// No part of a crystal is further from the axis \[m\].
    pub(crate) fn outside(&self) -> f64 {
        libm::hypot(self.radius + self.size[2], self.half_module()[0])
    }

    pub(crate) fn check(&self) -> Result<(), RadiationError> {
        let sizes = [self.radius, self.pitch, self.energy, self.window[0]];
        let [across, along] = self.half_module();
        let sector = PI / f64::from(self.modules[0].max(1));
        let fits = self.modules[0] > 2
            && across <= self.radius * libm::tan(sector)
            && 2.0 * along <= self.pitch * (1.0 + 1e-9);
        if self.crystals.contains(&0)
            || self.modules.contains(&0)
            || self.block.contains(&0)
            || !sizes
                .iter()
                .chain(&self.size)
                .all(|v| *v > 0.0 && v.is_finite())
            || !(self.window[1] > self.window[0] && self.time >= 0.0)
            || !fits
        {
            return Err(RadiationError::Settings(
                "a ring needs crystals that fit, and a window of energies",
            ));
        }
        Ok(())
    }

    /// Where a module of the first circle looks from: outward, and across.
    fn module(&self, number: u32) -> [Vec3; 2] {
        let angle = TAU * (f64::from(number) + 0.5) / f64::from(self.modules[0]);
        let (sin, cos) = libm::sincos(angle);
        [[cos, sin, 0.0], [-sin, cos, 0.0]]
    }

    /// The middle of the near end of a crystal, and where that looks.
    pub fn place(&self, crystal: u32) -> (Vec3, Vec3) {
        let [around, _] = self.circles();
        let [i, level] = [crystal % around, crystal / around];
        let [out, across] = self.module(i / self.crystals[0]);
        let [own, up] = [(i, 0), (level, 1)].map(|(i, axis)| {
            let i = f64::from(i % self.crystals[axis]) + 0.5;
            i * self.size[axis] - self.half_module()[axis]
        });
        let z = (f64::from(level / self.crystals[1]) + 0.5) * self.pitch - self.half_length() + up;
        let place = along(out.map(|v| v * self.radius), across, own);
        ([place[0], place[1], z], out.map(|v| -v))
    }

    /// The crystal at a point of a module, or the one that is close to a point between them.
    pub fn crystal_at(&self, point: Vec3) -> u32 {
        let whole = |v: f64, most: u32| (v.max(0.0) as u32).min(most - 1);
        let turn = libm::atan2(point[1], point[0]) / TAU;
        let turn = turn - libm::floor(turn);
        let module = whole(turn * f64::from(self.modules[0]), self.modules[0]);
        let [_, across] = self.module(module);
        let half = self.half_module();
        let off = across[0] * point[0] + across[1] * point[1] + half[0];
        let i = module * self.crystals[0] + whole(off / self.size[0], self.crystals[0]);
        let high = (point[2] + self.half_length()) / self.pitch;
        let circle = whole(high, self.modules[1]);
        let up = (high - f64::from(circle) - 0.5) * self.pitch + half[1];
        let level = circle * self.crystals[1] + whole(up / self.size[1], self.crystals[1]);
        level * self.circles()[0] + i
    }

    /// The block of a crystal.
    pub fn block_of(&self, crystal: u32) -> u32 {
        let [around, _] = self.circles();
        let blocks = around.div_ceil(self.block[0]);
        crystal / around / self.block[1] * blocks + crystal % around / self.block[0]
    }

    /// The same space with the ring around it, as [`Flight`] needs it. Bodies and matters of the space come
    /// after one for nothing and those for the modules.
    ///
    /// # Errors
    ///
    /// If the space doesn't fit into the ring.
    pub fn around(&self, space: &Space) -> Result<Space, RadiationError> {
        self.check()?;
        let first = &space.bodies[0];
        let wide = libm::hypot(first.center()[0], first.center()[1]) + first.reach();
        let upright = first.shape == Shape::Tube && first.axes()[2][2].abs() > 1.0 - 1e-9;
        let wide = if upright {
            libm::hypot(first.center()[0], first.center()[1]) + first.size()[0].max(first.size()[1])
        } else {
            wide
        };
        if wide >= self.radius {
            return Err(RadiationError::Settings(
                "the space doesn't fit into the ring",
            ));
        }
        let long = self
            .half_length()
            .max(first.center()[2].abs() + first.reach())
            + 0.01;
        let mut matters = vec![Matter::air(1e-9), self.matter.clone()];
        matters.extend(space.matters.iter().cloned());
        let mut bodies = vec![Body::tube(0, self.outside() + 0.01, long)];
        let half = self.half_module();
        for number in 0..self.modules[0] * self.modules[1] {
            let [out, across] = self.module(number % self.modules[0]);
            let level = f64::from(number / self.modules[0]) + 0.5;
            let place = out.map(|v| v * (self.radius + 0.5 * self.size[2]));
            let z = level * self.pitch - self.half_length();
            bodies.push(
                Body::block(1, [0.5 * self.size[2], half[0], half[1]])
                    .facing(out, across)
                    .at([place[0], place[1], z]),
            );
        }
        bodies.extend(space.bodies.iter().map(|body| {
            let mut body = *body;
            body.matter += 2;
            body
        }));
        let mut around = Space::new(matters, bodies)?;
        around.flat = space.flat;
        Ok(around)
    }

    /// What the crystals say if a photon left energy in them: where, how much, and when.
    fn read(&self, left: &[(Vec3, f64, f64)], dice: &mut Dice) -> Option<Hit> {
        let mut crystals: Vec<(u32, f64, f64)> = vec![];
        for (place, energy, time) in left {
            let own = self.crystal_at(*place);
            match crystals.iter_mut().find(|(crystal, ..)| *crystal == own) {
                Some(found) => {
                    found.1 += energy;
                    found.2 = found.2.min(*time);
                }
                None => crystals.push((own, *energy, *time)),
            }
        }
        let block = |own: u32| {
            let parts = crystals.iter().filter(move |c| self.block_of(c.0) == own);
            parts.fold((0.0, f64::INFINITY), |(sum, first), part| {
                (sum + part.1, part.2.min(first))
            })
        };
        let best = crystals
            .iter()
            .map(|(crystal, ..)| self.block_of(*crystal))
            .max_by(|a, b| block(*a).0.total_cmp(&block(*b).0))?;
        let (energy, time) = block(best);
        let crystal = crystals
            .iter()
            .filter(|(crystal, ..)| self.block_of(*crystal) == best)
            .max_by(|a, b| a.1.total_cmp(&b.1))?
            .0;
        let energy = energy + self.energy_blur(energy) * dice.normal();
        let time = time + self.time_blur() * dice.normal();
        (self.window[0]..=self.window[1])
            .contains(&energy)
            .then_some(Hit {
                crystal,
                energy,
                time,
            })
    }

    /// Standard deviation of a measured energy: it grows like the noise of the light \[MeV\].
    pub(crate) fn energy_blur(&self, energy: f64) -> f64 {
        self.energy / WIDTH * (energy * ELECTRON).sqrt()
    }

    /// Standard deviation of one measured time \[ns\].
    pub(crate) fn time_blur(&self) -> f64 {
        self.time / WIDTH * std::f64::consts::FRAC_1_SQRT_2
    }

    /// Follow decays with the full physics, on all processors. `space` is that of the tracer, without the
    /// ring. They are numbered from `first`.
    ///
    /// # Errors
    ///
    /// If the space doesn't fit into the ring, or the uptake isn't one of the space.
    pub fn pairs(
        &self,
        space: &Space,
        uptake: &Uptake,
        first: u64,
        count: u64,
        seed: u64,
    ) -> Result<Vec<Pair>, RadiationError> {
        let around = self.around(space)?;
        let shares = uptake.shares(space)?;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get() as u64);
        let part = count.div_ceil(threads).max(64);
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..count.div_ceil(part))
                .map(|i| {
                    let (around, shares) = (&around, &shares);
                    let own = first + i * part..first + ((i + 1) * part).min(count);
                    scope.spawn(move || {
                        own.map(|number| self.pair(space, around, uptake, shares, [seed, number]))
                            .collect::<Result<Vec<Pair>, _>>()
                    })
                })
                .collect();
            let mut all = vec![];
            for worker in workers {
                match worker.join() {
                    Ok(done) => all.extend(done?),
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            }
            Ok(all)
        })
    }

    fn pair(
        &self,
        space: &Space,
        around: &Space,
        uptake: &Uptake,
        shares: &[(f64, usize)],
        [seed, number]: [u64; 2],
    ) -> Result<Pair, RadiationError> {
        let flat = space.flat;
        let dice = &mut Dice::new(seed, 4 * number);
        let decay = uptake.place(space, shares, dice);
        let positron = Particle {
            kind: Kind::Positron,
            at: decay,
            along: dice.direction(flat),
            energy: uptake.tracer.energy(dice).max(1e-3),
            time: 0.0,
        };
        let mut end = End(decay);
        Flight::run(space, SLOW, &[positron], [seed, 4 * number + 1], &mut end)?;
        let mut pair = Pair {
            decay,
            end: end.0,
            ..Pair::default()
        };
        let direction = dice.direction(flat);
        let (a, b) = if flat {
            ([-direction[1], direction[0], 0.0], [0.0; 3])
        } else {
            sides(direction)
        };
        let [u, v] = [0; 2].map(|_| APART / WIDTH * dice.normal());
        let other = unit(along(along(direction.map(|v| -v), a, u), b, v));
        for (i, way) in [direction, other].into_iter().enumerate() {
            let photon = Particle {
                kind: Kind::Photon,
                at: pair.end,
                along: way,
                energy: ELECTRON,
                time: 0.0,
            };
            let mut seen = Photon {
                energy: ELECTRON,
                modules: self.modules[0] * self.modules[1],
                ..Photon::default()
            };
            let history = [seed, 4 * number + 2 + i as u64];
            Flight::run(around, PHOTONS_ONLY, &[photon], history, &mut seen)?;
            pair.hits[i] = self.read(&seen.left, dice);
            pair.turned[i] = seen.turned;
            pair.ways[i] = seen.way;
        }
        Ok(pair)
    }
}

impl Pair {
    /// Where the decay seems to be: on the line between two crystals, as far from their middle as the times
    /// say. `None` if not both were hit.
    pub fn guess(&self, ring: &Ring) -> Option<[Vec3; 3]> {
        let [Some(a), Some(b)] = self.hits else {
            return None;
        };
        let [from, to] = [a, b].map(|hit| ring.place(hit.crystal).0);
        let middle: Vec3 = std::array::from_fn(|i| 0.5 * (from[i] + to[i]));
        let way: Vec3 = std::array::from_fn(|i| to[i] - from[i]);
        let far = 0.5 * LIGHT * (a.time - b.time);
        Some([from, along(middle, way.map(|v| v / length(way)), far), to])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crystals_are_where_they_say() {
        let ring = Ring::for_people();
        let ball = |r| Space::new(vec![Matter::water()], vec![Body::ball(0, r)]).unwrap();
        let around = ring.around(&ball(0.1)).unwrap();
        for crystal in (0..ring.count()).step_by(97) {
            let (place, normal) = ring.place(crystal);
            let inside = along(place, normal, -0.01);
            assert_eq!(ring.crystal_at(inside), crystal);
            // The full physics has them at the same places.
            let body = around.body_at(inside).unwrap();
            assert_eq!(around.bodies[body].matter, 1);
            let circles = [crystal % 760 / 20, crystal / 760 / 10];
            assert_eq!(body as u32, 1 + circles[1] * 38 + circles[0]);
        }
        // 8 rings of 38 modules, each with 4 x 2 blocks.
        assert_eq!(ring.block_of(ring.count() - 1), 8 * 38 * 8 - 1);
        assert!(ring.around(&ball(0.5)).is_err());
    }

    /// Mean energies as in Conti and Eriksson 2016.
    #[test]
    fn positrons_have_the_right_energy() {
        for (tracer, mean) in [
            (Tracer::FLUORINE, 0.250),
            (Tracer::CARBON, 0.386),
            (Tracer::OXYGEN, 0.735),
            (Tracer::GALLIUM, 0.836),
        ] {
            let own = tracer.mean();
            println!("{}: {own:.4} MeV, {mean}", tracer.name);
            // The push of a heavier nucleus is a bit more complicated than the formula.
            assert!((own / mean - 1.0).abs() < 0.01);
            let dice = &mut Dice::new(1, 1);
            let drawn = (0..40_000).map(|_| tracer.energy(dice)).sum::<f64>() / 40_000.0;
            assert!((drawn / own - 1.0).abs() < 0.01, "{drawn}");
        }
    }
}
