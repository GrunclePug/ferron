//! Neutrons: they slow down by hitting nuclei, wander about as warm as the water, and get caught.
//!
//! A neutron has no charge, so nothing happens to it until it meets a nucleus. Hits on hydrogen take half
//! of its energy on average. Below some eV, the atoms move about as fast as the neutron, and hang on to
//! each other: there, the hydrogen of water has tables of its own ([`crate::nuclei::Bound`]), and other
//! nuclei are a gas.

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

/// Gets told where neutrons go.
pub trait Follower {
    fn hop(&mut self, hop: &Hop);

    /// Another one starts.
    fn start(&mut self, _number: u64, _neutron: &Neutron) {}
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

    /// Follow one neutron to its end.
    pub fn follow(&self, neutron: &Neutron, dice: &mut Dice, follower: &mut impl Follower) {
        let flat = self.space.flat;
        let mut at = neutron.at;
        let mut time = neutron.time;
        let mut way = neutron.along;
        if flat {
            (at[2], way[2]) = (0.0, 0.0);
        }
        let mut way = unit(way);
        // In eV from here on.
        let mut energy = (1e6 * neutron.energy).clamp(1e-9, FASTEST);
        // How much is left until it hits something, in mean free paths.
        let mut left = dice.far();
        while let Some(body) = self.space.body_at(at) {
            let meets = &self.meets[self.space.bodies[body].matter];
            let place = Grid::place(energy);
            let total = meets.total.at(place);
            let speed = Neutron::speed(1e-6 * energy);
            let border = self.space.border(body, at, way);
            let most = (self.until - time).max(0.0) * speed;
            let far = (left / total).min(border).min(most);
            let from = (at, time, energy);
            at = along(at, way, far);
            time += far / speed;
            let mut tell = |after: f64, met: Met| {
                follower.hop(&Hop {
                    from: from.0,
                    to: at,
                    time: [from.1, time],
                    energy: [1e-6 * from.2, 1e-6 * after],
                    body: body as u32,
                    met,
                });
            };
            if far >= most {
                return tell(energy, Met::Late);
            }
            if far >= border {
                left -= far * total;
                let next = across(at, way);
                if self.space.body_at(next).is_none() {
                    return tell(energy, Met::Left);
                }
                tell(energy, Met::Border);
                at = next;
                continue;
            }
            // Which nucleus, and what comes of it.
            let own = |&(i, atoms): &(usize, f64)| {
                atoms * NUCLEI.all[i].chances(place).iter().sum::<f64>()
            };
            let mut choice = dice.roll() * meets.parts.iter().map(own).sum::<f64>();
            let which = meets.parts.iter().position(|part| {
                choice -= own(part);
                choice < 0.0
            });
            let nucleus = &NUCLEI.all[meets.parts[which.unwrap_or(0)].0];
            let number = nucleus.number;
            let (after, cos, met) = match nucleus.way(place, energy, dice) {
                Way::Caught => return tell(0.0, Met::Caught(number)),
                Way::Broken => return tell(0.0, Met::Broken(number)),
                Way::Elastic => {
                    let (after, cos) = if number == 1 && energy < NUCLEI.water.most() {
                        NUCLEI.water.hit(energy, dice)
                    } else {
                        nucleus.hit(energy, 0.0, dice)
                    };
                    (after, cos, Met::Bounce(number))
                }
                Way::Level(level) => {
                    let (after, cos) = nucleus.hit(energy, nucleus.level_energy(level), dice);
                    (after, cos, Met::Excited(number))
                }
            };
            tell(after, met);
            energy = after.min(FASTEST);
            way = dice.turned(way, cos, flat);
            left = dice.far();
        }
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
                own.start(number, &neutron);
                self.follow(&neutron, &mut dice, &mut own);
            }
            own
        })
    }
}

/// How many neutrons there are at each energy when they are as warm as water at 293.6 K, for each MeV, as a
/// share of all: Maxwell's distribution.
pub fn as_warm_as_water(energy: f64) -> f64 {
    let warmth = 1e-6 * WARMTH;
    let x = energy / warmth;
    2.0 / std::f64::consts::PI.sqrt() * x.sqrt() * libm::exp(-x) / warmth
}
