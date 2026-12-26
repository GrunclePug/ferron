//! Neutrons: they slow down by hitting nuclei, wander about as warm as the water, and get caught.
//!
//! A neutron has no charge, so nothing happens to it until it meets a nucleus. Hits on hydrogen take half
//! of its energy on average. Below some eV, the atoms move about as fast as the neutron, and hang on to
//! each other: there, the hydrogen of water has tables of its own ([`crate::nuclei::Bound`]), and other
//! nuclei are a gas.

use std::sync::{Mutex, PoisonError};

use crate::dice::{Dice, Vec3, along, unit};
use crate::elements::element;
use crate::flight::{across, side_by_side};
use crate::nuclei::{FASTEST, Grid, NUCLEI, WARMTH, Way};
use crate::{LIGHT, RadiationError, Space};

/// Rest energy of a neutron \[MeV\].
pub const NEUTRON: f64 = 939.565_420_5;
/// Atoms in a mole, times 1e-24 cm² for a barn.
const AVOGADRO: f64 = 0.602_214_076;
/// How often the nucleus that is left when boron catches a neutron sends out a gamma ray of 0.478 MeV.
const LITHIUM_RAYS: f64 = 0.94;

/// A neutron somewhere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Neutron {
    /// \[m\]
    pub at: Vec3,
    /// Where it goes. Its length doesn't matter.
    pub along: Vec3,
    /// Energy of its motion \[MeV\], up to 10.
    pub energy: f64,
    /// \[ns\]
    pub time: f64,
}

impl Neutron {
    /// \[m/ns\]
    pub fn speed(energy: f64) -> f64 {
        LIGHT * (energy * (energy + 2.0 * NEUTRON)).sqrt() / (energy + NEUTRON)
    }

    /// The energy of a neutron from the fission of uranium 235, 2 MeV on average (Cranberg, Frye, Nereson
    /// and Rosen 1956) \[MeV\].
    pub fn fission(dice: &mut Dice) -> f64 {
        const WARM: f64 = 0.965;
        const MOVED: f64 = 2.29;
        loop {
            // The neutrons of a warm gas that flies off with the pieces of the nucleus.
            let cos = libm::cos(std::f64::consts::FRAC_PI_2 * dice.roll());
            let own = WARM * (dice.far() + dice.far() * cos * cos);
            let piece = 0.25 * WARM * WARM * MOVED;
            let energy = own + piece + 2.0 * (2.0 * dice.roll() - 1.0) * (own * piece).sqrt();
            if (1e-9..1e-6 * FASTEST).contains(&energy) {
                return energy;
            }
        }
    }
}

/// How a straight piece of the way of a neutron ends. The numbers are those of elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Met {
    /// Another body begins.
    Border,
    /// It bounces off a nucleus.
    Bounce(u32),
    /// It bounces off, and leaves a nucleus behind that sends out gamma rays.
    Excited(u32),
    /// A nucleus keeps it, and sends out gamma rays.
    Caught(u32),
    /// The nucleus breaks into charged pieces, and it is gone.
    Broken(u32),
    /// It leaves space.
    Left,
    /// It was still there at the end of the time.
    Late,
}

impl Met {
    /// Whether it is the last one.
    pub fn ends(self) -> bool {
        !matches!(self, Self::Border | Self::Bounce(_) | Self::Excited(_))
    }

    /// The gamma ray that says so \[MeV\], and how often there is one: 2.22 MeV from hydrogen, 0.48 MeV from
    /// boron. Others are rare, and have many.
    pub fn ray(self) -> Option<(f64, f64)> {
        match self {
            Self::Caught(1) => Some((2.223, 1.0)),
            Self::Broken(5) => Some((0.478, LITHIUM_RAYS)),
            _ => None,
        }
    }
}

/// A straight piece of the way of a neutron.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hop {
    pub from: Vec3,
    pub to: Vec3,
    /// When it is there \[ns\].
    pub time: [f64; 2],
    /// Its energy on the way, and after the hit \[MeV\]. The last one is 0 if it is caught.
    pub energy: [f64; 2],
    /// Which of [`Space::bodies`] it is in.
    pub body: u32,
    pub met: Met,
}

/// A neutron on its way.
#[derive(Clone, Debug)]
pub struct Walk {
    at: Vec3,
    way: Vec3,
    /// \[eV\]
    energy: f64,
    time: f64,
    /// How much is left until it hits something, in mean free paths.
    left: f64,
    over: bool,
    dice: Dice,
}

/// Gets told where neutrons go.
pub trait Follower {
    fn hop(&mut self, hop: &Hop);

    /// The hops after this are those of the neutron with this number.
    fn turn_to(&mut self, _number: u64) {}
}

impl Follower for Vec<Hop> {
    fn hop(&mut self, hop: &Hop) {
        self.push(*hop);
    }
}

/// What neutrons meet in one kind of matter.
#[derive(Clone, Debug)]
struct Meets {
    /// Which of [`NUCLEI`], and how many there are for each barn and metre.
    parts: Vec<(usize, f64)>,
    /// All chances by energy \[1/m\].
    total: Grid,
}

/// A space that neutrons fly through. Its water is at 293.6 K.
#[derive(Clone, Debug)]
pub struct Neutrons {
    space: Space,
    meets: Vec<Meets>,
    /// Neutrons aren't followed after this time \[ns\].
    pub until: f64,
}

impl Neutrons {
    /// # Errors
    ///
    /// If something has elements other than hydrogen, boron, carbon and oxygen. All hydrogen moves as in
    /// water, whatever it is in.
    pub fn new(space: &Space) -> Result<Self, RadiationError> {
        let meets = space.matters.iter().map(|matter| {
            let mut parts = vec![];
            for &(number, share) in &matter.parts {
                let atoms = matter.density * share / element(number).weight * AVOGADRO * 100.0;
                let before = parts.len();
                parts.extend(
                    (0..NUCLEI.all.len())
                        .filter(|i| NUCLEI.all[*i].number == number)
                        .map(|i| (i, atoms * NUCLEI.all[i].share)),
                );
                if parts.len() == before {
                    return Err(RadiationError::Space(
                        "neutrons only know hydrogen, boron, carbon and oxygen",
                    ));
                }
            }
            let total = Grid::new(|energy| {
                let place = Grid::place(energy);
                parts
                    .iter()
                    .map(|&(i, atoms)| atoms * NUCLEI.all[i].chances(place).iter().sum::<f64>())
                    .sum()
            });
            Ok(Meets { parts, total })
        });
        Ok(Self {
            meets: meets.collect::<Result<_, _>>()?,
            space: space.clone(),
            until: f64::INFINITY,
        })
    }

    /// Stop at some time \[ns\].
    pub fn until(mut self, time: f64) -> Self {
        self.until = time;
        self
    }

    /// How often a neutron meets a nucleus on a metre of one of [`Space::matters`], by its energy \[MeV\].
    pub fn chance(&self, matter: usize, energy: f64) -> f64 {
        self.meets[matter].total.at(Grid::place(1e6 * energy))
    }

    /// How often one is caught there, or breaks a nucleus.
    pub fn lost(&self, matter: usize, energy: f64) -> f64 {
        let place = Grid::place(1e6 * energy);
        let own = |&(i, atoms): &(usize, f64)| {
            let [_, _, caught, broken] = NUCLEI.all[i].chances(place);
            atoms * (caught + broken)
        };
        self.meets[matter].parts.iter().map(own).sum()
    }

    /// Let one begin. [`Self::hop`] says what it does.
    pub fn start(&self, neutron: &Neutron, mut dice: Dice) -> Walk {
        let flat = self.space.flat;
        let level = |v: Vec3| if flat { [v[0], v[1], 0.0] } else { v };
        Walk {
            at: level(neutron.at),
            way: unit(level(neutron.along)),
            energy: (1e6 * neutron.energy).clamp(1e-9, FASTEST),
            time: neutron.time,
            left: dice.far(),
            over: false,
            dice,
        }
    }

    /// Follow a neutron until something happens to it. There is nothing after a hop that
    /// [ends](Met::ends) it, or for one that starts outside.
    pub fn hop(&self, walk: &mut Walk) -> Option<Hop> {
        let body = self.space.body_at(walk.at).filter(|_| !walk.over)?;
        let meets = &self.meets[self.space.bodies[body].matter];
        let energy = walk.energy;
        let place = Grid::place(energy);
        let total = meets.total.at(place);
        let speed = Neutron::speed(1e-6 * energy);
        let border = self.space.border(body, walk.at, walk.way);
        let most = (self.until - walk.time).max(0.0) * speed;
        let far = (walk.left / total).min(border).min(most);
        let from = (walk.at, walk.time);
        walk.at = along(walk.at, walk.way, far);
        walk.time += far / speed;
        let to = walk.at;
        let met = if far >= most {
            Met::Late
        } else if far >= border {
            walk.left -= far * total;
            walk.at = across(walk.at, walk.way);
            if self.space.body_at(walk.at).is_none() {
                Met::Left
            } else {
                Met::Border
            }
        } else {
            self.hit(walk, meets, place)
        };
        walk.over = met.ends();
        Some(Hop {
            from: from.0,
            to,
            time: [from.1, walk.time],
            energy: [1e-6 * energy, 1e-6 * walk.energy],
            body: body as u32,
            met,
        })
    }

    /// Which nucleus a neutron hits, and what comes of it.
    fn hit(&self, walk: &mut Walk, meets: &Meets, place: (usize, f32)) -> Met {
        let (energy, dice) = (walk.energy, &mut walk.dice);
        let own =
            |&(i, atoms): &(usize, f64)| atoms * NUCLEI.all[i].chances(place).iter().sum::<f64>();
        let mut choice = dice.roll() * meets.parts.iter().map(own).sum::<f64>();
        let which = meets.parts.iter().position(|part| {
            choice -= own(part);
            choice < 0.0
        });
        let nucleus = &NUCLEI.all[meets.parts[which.unwrap_or(0)].0];
        let number = nucleus.number;
        let ((after, cos), met) = match nucleus.way(place, energy, dice) {
            Way::Caught => ((0.0, 1.0), Met::Caught(number)),
            Way::Broken => ((0.0, 1.0), Met::Broken(number)),
            Way::Elastic if number == 1 && energy < NUCLEI.water.most() => {
                (NUCLEI.water.hit(energy, dice), Met::Bounce(number))
            }
            Way::Elastic => (nucleus.hit(energy, 0.0, dice), Met::Bounce(number)),
            Way::Level(level) => {
                let level = nucleus.level_energy(level);
                (nucleus.hit(energy, level, dice), Met::Excited(number))
            }
        };
        walk.energy = after.min(FASTEST);
        if !met.ends() {
            walk.way = dice.turned(walk.way, cos, self.space.flat);
            walk.left = dice.far();
        }
        met
    }

    /// Follow many on all processors. `source` says where each starts, and `follower` makes what watches the
    /// next `together` of them, from the number of the first. The answers are in order, and don't depend on
    /// the number of processors.
    pub fn many<F: Follower + Send>(
        &self,
        source: impl Fn(u64, &mut Dice) -> Neutron + Sync,
        follower: impl Fn(u64) -> F + Sync,
        count: u64,
        together: u64,
        seed: u64,
    ) -> Vec<F> {
        let together = together.max(1);
        side_by_side(count.div_ceil(together), |group| {
            let mut own = follower(group * together);
            for number in group * together..((group + 1) * together).min(count) {
                let mut dice = Dice::new(seed, number);
                let neutron = source(number, &mut dice);
                own.turn_to(number);
                let mut walk = self.start(&neutron, dice);
                while let Some(hop) = self.hop(&mut walk) {
                    own.hop(&hop);
                }
            }
            own
        })
    }
}

/// One of a [`Crowd`].
#[derive(Clone, Debug)]
pub struct One {
    pub number: u64,
    /// What it does now, up to its next hit.
    pub hop: Hop,
    walk: Walk,
}

impl One {
    /// Where it is at some time of its hop \[ns\].
    pub fn at(&self, time: f64) -> Vec3 {
        let [from, to] = self.hop.time;
        let share = ((time - from) / (to - from).max(1e-300)).clamp(0.0, 1.0);
        std::array::from_fn(|i| self.hop.from[i] + (self.hop.to[i] - self.hop.from[i]) * share)
    }

    /// Its energy \[MeV\].
    pub fn energy(&self) -> f64 {
        self.hop.energy[0]
    }
}

/// How many of them a thread takes at a time.
const TOGETHER: usize = 512;

/// Many neutrons at the same moment. Each does the same as with [`Neutrons::many`], however time is cut
/// into pieces.
#[derive(Clone, Debug)]
pub struct Crowd {
    /// Those that are still there, by their numbers.
    pub ones: Vec<One>,
    /// \[ns\]
    pub time: f64,
}

impl Crowd {
    /// `source` says where each starts. All of them have to do so at the same time.
    pub fn new(
        neutrons: &Neutrons,
        source: impl Fn(u64, &mut Dice) -> Neutron,
        count: u64,
        seed: u64,
    ) -> Self {
        let mut time = 0.0;
        let ones = (0..count)
            .filter_map(|number| {
                let mut dice = Dice::new(seed, number);
                let neutron = source(number, &mut dice);
                time = neutron.time;
                let mut walk = neutrons.start(&neutron, dice);
                let hop = neutrons.hop(&mut walk)?;
                Some(One { number, hop, walk })
            })
            .collect();
        Self { ones, time }
    }

    /// Let time pass until some moment \[ns\], on all processors. Followers hear of all hops that end
    /// before it, and their answers are in order.
    pub fn pass<F: Follower + Send>(
        &mut self,
        neutrons: &Neutrons,
        time: f64,
        follower: impl Fn() -> F + Sync,
    ) -> Vec<F> {
        self.time = time;
        let parts: Vec<Mutex<&mut [One]>> =
            self.ones.chunks_mut(TOGETHER).map(Mutex::new).collect();
        let answers = side_by_side(parts.len() as u64, |part| {
            let mut own = follower();
            // Each part is taken once.
            let mut ones = parts[part as usize]
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for one in ones.iter_mut().filter(|one| one.hop.time[1] <= time) {
                own.turn_to(one.number);
                while one.hop.time[1] <= time {
                    own.hop(&one.hop);
                    let Some(next) = neutrons.hop(&mut one.walk) else {
                        break;
                    };
                    one.hop = next;
                }
            }
            own
        });
        drop(parts);
        self.ones
            .retain(|one| one.hop.time[1] > time || !one.hop.met.ends());
        answers
    }
}

/// How many neutrons there are at each energy when they are as warm as water at 293.6 K, for each MeV, as a
/// share of all: Maxwell's distribution.
pub fn as_warm_as_water(energy: f64) -> f64 {
    let warmth = 1e-6 * WARMTH;
    let x = energy / warmth;
    2.0 / std::f64::consts::PI.sqrt() * x.sqrt() * libm::exp(-x) / warmth
}
