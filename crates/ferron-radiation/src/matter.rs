//! What things are made of, and what that means for what flies through them.

use crate::elements::{self, Curve, SHARES};
use crate::optics::{self, Flash, Optics};
use crate::{ELECTRON, RadiationError};

/// Fine structure constant.
pub const ALPHA: f64 = 1.0 / 137.035_999;
/// `4 pi N r_e^2 m_e` \[MeV cm²/mol\].
const LOSS: f64 = 0.307_075;
/// Moles for each gram, times a barn in cm².
const PER_BARN: f64 = 0.602_214_076;
/// Square of the radius of an electron \[barn\].
pub const RADIUS_SQUARED: f64 = 0.079_407_877;

/// Kinds of what a photon can do, in the order of the tables.
pub const PHOTON_FATES: usize = 5;

/// Energies of the table of light from braking.
const NODES: usize = 121;
const NODES_A_DECADE: f64 = 15.0;
const FIRST_NODE: f64 = 1e-3;

/// How electrons in dense matter weaken the field of what flies past, after Sternheimer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Screening {
    pub a: f64,
    pub k: f64,
    pub x0: f64,
    pub x1: f64,
    pub c: f64,
    pub d0: f64,
}

/// What an electron loses to light at one energy.
#[derive(Clone, Copy, Debug, Default)]
struct Braking {
    /// \[MeV/m\]
    loss: f64,
    /// The shape of the spectrum at [`SHARES`].
    shape: [f64; 9],
}

/// A kind of matter.
#[derive(Clone, Debug)]
pub struct Matter {
    pub name: String,
    /// \[g/cm³\]
    pub density: f64,
    /// Elements by number, and their share of the mass.
    pub parts: Vec<(u32, f64)>,
    /// Mean energy that it takes to excite it \[eV\].
    pub excitation: f64,
    pub screening: Screening,
    /// How it treats light. Without this, light can't get in.
    pub optics: Option<Optics>,
    /// The light it gives off when something loses energy in it.
    pub flash: Option<Flash>,
    /// Electrons for each gram, in moles.
    charge: f64,
    /// Chances of photons for each metre by energy: the energies, then coherent, incoherent,
    /// photoelectric, and pairs at nuclei and electrons.
    photons: (Vec<f64>, Vec<[f64; PHOTON_FATES]>),
    braking: Vec<Braking>,
    /// Single scattering of charged particles: the strength \[MeV²/m\], and two numbers for the
    /// angle below which electrons hide the nuclei.
    pub(crate) scattering: [f64; 3],
}

impl Matter {
    /// Mix elements by their share of the mass, at a density \[g/cm³\]. The mean excitation energy
    /// \[eV\] is 0 for a guess from the elements, which can be 10% off.
    ///
    /// # Errors
    ///
    /// If there are no elements, one isn't 1 to 92, or a number is negative or not finite.
    pub fn new(
        name: &str,
        density: f64,
        parts: &[(u32, f64)],
        excitation: f64,
    ) -> Result<Self, RadiationError> {
        let whole: f64 = parts.iter().map(|part| part.1).sum();
        let fine = |v: f64| v > 0.0 && v.is_finite();
        if parts.is_empty()
            || !fine(density)
            || !fine(whole)
            || excitation < 0.0
            || !excitation.is_finite()
            || parts
                .iter()
                .any(|part| !(1..=92).contains(&part.0) || !fine(part.1))
        {
            return Err(RadiationError::Matter(name.to_owned()));
        }
        let parts: Vec<(u32, f64)> = parts.iter().map(|&(z, w)| (z, w / whole)).collect();
        let moles = |&(z, w): &(u32, f64)| w / elements::element(z).weight;
        let charge: f64 = parts
            .iter()
            .map(|part| moles(part) * f64::from(part.0))
            .sum();
        let excitation = if excitation > 0.0 {
            excitation
        } else {
            // Bragg's rule, with values that rise a bit slower than the charge.
            let sum: f64 = parts
                .iter()
                .map(|part| {
                    let z = f64::from(part.0);
                    let own = if part.0 == 1 {
                        19.2
                    } else {
                        16.0 * libm::pow(z, 0.9)
                    };
                    moles(part) * z * libm::log(own)
                })
                .sum();
            libm::exp(sum / charge)
        };
        let mut matter = Self {
            name: name.to_owned(),
            density,
            screening: Screening::guess(density, charge, excitation),
            excitation,
            optics: None,
            flash: None,
            charge,
            photons: (vec![], vec![]),
            braking: vec![],
            scattering: [0.0; 3],
            parts,
        };
        matter.fill_photons();
        matter.fill_braking();
        matter.fill_scattering();
        Ok(matter)
    }

    /// Moles of electrons in a cubic centimetre, for each of its elements.
    pub fn electrons_by_element(&self) -> impl Iterator<Item = (u32, f64)> {
        self.parts.iter().map(|&(z, share)| {
            let moles = self.density * share / elements::element(z).weight;
            (z, moles * f64::from(z))
        })
    }

    /// Mix elements by the number of atoms in a molecule.
    ///
    /// # Errors
    ///
    /// The same as for [`Self::new`].
    pub fn molecule(
        name: &str,
        density: f64,
        atoms: &[(u32, f64)],
        excitation: f64,
    ) -> Result<Self, RadiationError> {
        let parts: Vec<(u32, f64)> = atoms
            .iter()
            .filter(|atom| (1..=92).contains(&atom.0))
            .map(|&(z, count)| (z, count * elements::element(z).weight))
            .collect();
        if parts.len() != atoms.len() {
            return Err(RadiationError::Matter(name.to_owned()));
        }
        Self::new(name, density, &parts, excitation)
    }

    pub fn with_screening(mut self, [a, k, x0, x1, c, d0]: [f64; 6]) -> Self {
        self.screening = Screening {
            a,
            k,
            x0,
            x1,
            c,
            d0,
        };
        self
    }

    pub fn with_optics(mut self, optics: Optics) -> Self {
        self.optics = Some(optics);
        self
    }

    pub fn with_flash(mut self, flash: Flash) -> Self {
        self.flash = Some(flash);
        self
    }

    /// Turn chances for each atom of an element \[barn\] into chances for each metre.
    fn a_metre(&self, (z, share): (u32, f64)) -> f64 {
        share / elements::element(z).weight * PER_BARN * self.density * 100.0
    }

    fn fill_photons(&mut self) {
        let mut energies: Vec<f64> = vec![];
        for &(z, _) in &self.parts {
            let element = elements::element(z);
            for curve in Self::curves(element) {
                energies.extend(curve.places());
            }
        }
        // Each side of an edge has its own point.
        let edges: Vec<f64> = energies
            .iter()
            .flat_map(|&e| [e * (1.0 - 1e-6), e])
            .collect();
        energies = edges;
        energies.sort_by(f64::total_cmp);
        energies.dedup_by(|a, b| (*a / *b - 1.0).abs() < 1e-7);
        let rates = energies
            .iter()
            .map(|&energy| {
                let mut all = [0.0; PHOTON_FATES];
                for &part in &self.parts {
                    let some = self.a_metre(part);
                    for (sum, curve) in all.iter_mut().zip(Self::curves(elements::element(part.0)))
                    {
                        *sum += some * curve.at(energy);
                    }
                }
                all
            })
            .collect();
        self.photons = (energies, rates);
    }

    fn curves(element: &elements::Element) -> [&Curve; PHOTON_FATES] {
        [
            &element.coherent,
            &element.incoherent,
            &element.photoelectric,
            &element.pairs[0],
            &element.pairs[1],
        ]
    }

    /// How often a photon does each thing on a metre: scatters off a whole atom, scatters off an
    /// electron, is swallowed by an atom, and becomes a pair at a nucleus or at an electron.
    ///
    /// The tables go from 1 keV to 100 GeV.
    pub fn photon_rates(&self, energy: f64) -> [f64; PHOTON_FATES] {
        let (energies, rates) = &self.photons;
        let above = energies
            .partition_point(|e| *e <= energy)
            .clamp(1, energies.len() - 1);
        let (e0, e1) = (energies[above - 1], energies[above]);
        let t = (libm::log(energy / e0) / libm::log(e1 / e0)).max(0.0);
        std::array::from_fn(|i| {
            let (a, b) = (rates[above - 1][i], rates[above][i]);
            if a > 0.0 && b > 0.0 {
                a * libm::exp(libm::log(b / a) * t)
            } else {
                a + (b - a) * t.min(1.0)
            }
        })
    }

    /// Mass attenuation coefficient \[cm²/g\]: everything a photon can do, for each gram.
    pub fn attenuation(&self, energy: f64) -> f64 {
        self.photon_rates(energy).iter().sum::<f64>() / (100.0 * self.density)
    }

    /// Choose the element that a photon meets when it does one of these things.
    pub(crate) fn choose(&self, fate: usize, energy: f64, dice: f64) -> u32 {
        let rates = self.parts.iter().map(|&part| {
            self.a_metre(part) * Self::curves(elements::element(part.0))[fate].at(energy)
        });
        let whole: f64 = rates.clone().sum();
        let mut left = dice * whole;
        for (rate, part) in rates.zip(&self.parts) {
            left -= rate;
            if left <= 0.0 {
                return part.0;
            }
        }
        self.parts[self.parts.len() - 1].0
    }

    fn fill_braking(&mut self) {
        self.braking = (0..NODES)
            .map(|i| {
                let energy = FIRST_NODE * libm::pow(10.0, i as f64 / NODES_A_DECADE);
                let mut all = Braking::default();
                for &part in &self.parts {
                    let element = elements::element(part.0);
                    let loss = self.a_metre(part) * element.braking.at(energy);
                    all.loss += loss;
                    for (sum, own) in all.shape.iter_mut().zip(element.spectrum(energy)) {
                        *sum += loss * own;
                    }
                }
                all.shape = all.shape.map(|v| v / all.loss);
                all
            })
            .collect();
    }

    /// What an electron or positron loses to light on a metre \[MeV\], and the shape of its spectrum
    /// at fixed shares of the energy: energy times number, with an integral of 1.
    pub fn braking(&self, energy: f64) -> (f64, [f64; 9]) {
        let at = libm::log10(energy / FIRST_NODE) * NODES_A_DECADE;
        let at = at.clamp(0.0, (NODES - 1) as f64);
        let low = (at as usize).min(NODES - 2);
        let t = at - low as f64;
        let (a, b) = (&self.braking[low], &self.braking[low + 1]);
        let shape = std::array::from_fn(|i| a.shape[i] * (1.0 - t) + b.shape[i] * t);
        (a.loss * libm::exp(libm::log(b.loss / a.loss) * t), shape)
    }

    /// Atoms of each element that an electron frees an electron of the innermost shell from, on a metre.
    pub fn freed(&self, energy: f64) -> impl Iterator<Item = (u32, f64)> {
        self.parts.iter().map(move |&part| {
            let rate = self.a_metre(part) * elements::element(part.0).freeing.at(energy);
            (part.0, rate)
        })
    }

    /// What photons that go through leave behind on a metre \[MeV/m\], if electrons stay where they are
    /// set free and X-rays of atoms get away nowhere. It is what a dose meter in thin matter sees.
    pub fn left_behind(&self, energy: f64) -> f64 {
        let [_, compton, swallowed, ..] = self.photon_rates(energy);
        energy * (swallowed + compton * crate::compton_loss(energy))
    }

    fn fill_scattering(&mut self) {
        // Moliere's angle, below which the electrons of an atom hide its nucleus, for each element.
        // The mean of its logarithm counts for a mixture.
        let (mut strength, mut size, mut squares) = (0.0, 0.0, 0.0);
        for &part in &self.parts {
            let z = f64::from(part.0);
            let own = std::f64::consts::PI
                * RADIUS_SQUARED
                * ELECTRON
                * ELECTRON
                * z
                * (z + 1.0)
                * self.a_metre(part);
            strength += own;
            // The momentum that belongs to the radius of an atom after Thomas and Fermi [MeV].
            let momentum = ALPHA * ELECTRON / 0.885_34 * libm::cbrt(z);
            size += own * libm::log(momentum * momentum / 4.0);
            squares += own * (ALPHA * z) * (ALPHA * z);
        }
        self.scattering = [strength, libm::exp(size / strength), squares / strength];
    }

    /// Electrons in a cubic metre, times the classic area of an electron \[1/m\].
    pub(crate) fn electrons(&self) -> f64 {
        self.charge * self.density * 100.0 * PER_BARN * RADIUS_SQUARED
    }

    /// `K Z/A rho` \[MeV/m\]: what most formulas for energy loss begin with.
    pub(crate) fn loss_unit(&self) -> f64 {
        LOSS * self.charge * self.density * 100.0
    }

    /// Mass of what slows a high-energy electron to 1/e by light \[g/cm²\], from the formula of
    /// Tsai (1974).
    pub fn radiation_length(&self) -> f64 {
        let sum: f64 = self
            .parts
            .iter()
            .map(|&(number, share)| {
                let z = f64::from(number);
                let (far, near) = match number {
                    1 => (5.31, 6.144),
                    2 => (4.79, 5.621),
                    3 => (4.74, 5.805),
                    4 => (4.71, 5.924),
                    _ => (
                        libm::log(184.15 / libm::cbrt(z)),
                        libm::log(1194.0 / libm::cbrt(z * z)),
                    ),
                };
                let a = (ALPHA * z) * (ALPHA * z);
                let coulomb = a
                    * (1.0 / (1.0 + a) + 0.202_06 - 0.0369 * a + 0.0083 * a * a
                        - 0.002 * a * a * a);
                share * (z * z * (far - coulomb) + z * near)
                    / (716.408 * elements::element(number).weight)
            })
            .sum();
        1.0 / sum
    }

    /// Radiation length \[m\].
    pub fn shower_length(&self) -> f64 {
        self.radiation_length() / (100.0 * self.density)
    }

    /// Energy \[MeV\] at which electrons lose as much to light as to atoms, after Rossi: what they
    /// lose to atoms on a radiation length.
    pub fn critical_energy(&self) -> f64 {
        let long = self.shower_length();
        let mut energy = 50.0;
        for _ in 0..30 {
            energy = crate::charged::collisions(self, crate::Kind::Electron, energy) * long;
        }
        energy
    }
}

impl Screening {
    /// Sternheimer and Peierls (1971) for matter that nobody measured.
    fn guess(density: f64, charge: f64, excitation: f64) -> Self {
        let plasma = 28.816 * (density * charge).sqrt();
        let c = 2.0 * libm::log(excitation / plasma) + 1.0;
        let gas = density < 0.05;
        let (x0, x1) = if gas {
            match c {
                c if c < 10.0 => (1.6, 4.0),
                c if c < 10.5 => (1.7, 4.0),
                c if c < 11.0 => (1.8, 4.0),
                c if c < 11.5 => (1.9, 4.0),
                c if c < 12.25 => (2.0, 4.0),
                c if c < 13.804 => (2.0, 5.0),
                c => (0.326 * c - 2.5, 5.0),
            }
        } else if excitation < 100.0 {
            (if c < 3.681 { 0.2 } else { 0.326 * c - 1.0 }, 2.0)
        } else {
            (if c < 5.215 { 0.2 } else { 0.326 * c - 1.5 }, 3.0)
        };
        let k = 3.0;
        let ten = 2.0 * std::f64::consts::LN_10;
        Self {
            a: (c - ten * x0) / libm::pow(x1 - x0, k),
            k,
            x0,
            x1,
            c,
            d0: 0.0,
        }
    }

    /// How much less is lost, for a momentum over the mass.
    pub fn at(&self, momentum: f64) -> f64 {
        let x = libm::log10(momentum);
        let far = 2.0 * std::f64::consts::LN_10 * x - self.c;
        if x >= self.x1 {
            far
        } else if x >= self.x0 {
            far + self.a * libm::pow(self.x1 - x, self.k)
        } else {
            self.d0 * libm::pow(10.0, 2.0 * (x - self.x0))
        }
    }
}

/// The integral of a shape between two shares, over the share if `rare` is false, and over its
/// logarithm if it is true.
pub(crate) fn shape_between(shape: &[f64; 9], low: f64, high: f64, rare: bool) -> f64 {
    let mut sum = 0.0;
    for i in 0..8 {
        let (x0, x1) = (SHARES[i], SHARES[i + 1]);
        let (a, b) = (x0.max(low), x1.min(high));
        if a >= b {
            continue;
        }
        let slope = (shape[i + 1] - shape[i]) / (x1 - x0);
        let start = shape[i] - slope * x0;
        sum += if rare {
            start * libm::log(b / a) + slope * (b - a)
        } else {
            start * (b - a) + 0.5 * slope * (b * b - a * a)
        };
    }
    sum
}

/// Kinds of matter that are ready to use. Excitation energies and screening are those of the Particle
/// Data Group (Groom, Mokhov and Striganov 2001).
///
/// # Panics
///
/// Never: the numbers are fine.
fn ready(matter: Result<Matter, RadiationError>, screening: [f64; 6]) -> Matter {
    matter
        .expect("the numbers are fine")
        .with_screening(screening)
}

fn seen(matter: Matter, row: impl Fn(f64) -> optics::Row) -> Matter {
    matter.with_optics(Optics::new(row).expect("the numbers are fine"))
}

impl Matter {
    pub fn water() -> Self {
        let water = Self::molecule("water", 1.0, &[(1, 2.0), (8, 1.0)], 79.7);
        seen(
            ready(water, [0.0912, 3.4773, 0.2400, 2.8004, 3.5017, 0.0]),
            optics::clean_water,
        )
    }

    /// The ice of the South Pole, with its effective scattering and its absorption at 400 nm \[1/m\].
    /// Between depths of 1500 and 2500 m they are about 0.02 to 0.05 and 0.005 to 0.015.
    pub fn ice(scatter: f64, absorb: f64) -> Self {
        let ice = Self::molecule("ice", 0.9216, &[(1, 2.0), (8, 1.0)], 79.7);
        seen(
            ready(ice, [0.0912, 3.4773, 0.2586, 2.8190, 3.5873, 0.0]),
            |nm| optics::deep_ice(nm, scatter, absorb),
        )
    }

    /// Air with a density \[g/cm³\], 0.001205 at sea level.
    pub fn air(density: f64) -> Self {
        let parts = [
            (6, 1.24e-4),
            (7, 0.755_267),
            (8, 0.231_781),
            (18, 0.012_827),
        ];
        // Thinner air screens less, and only from a higher energy on.
        let thin = libm::log(1.205e-3 / density);
        let shift = thin / (2.0 * std::f64::consts::LN_10);
        let c = 10.5961 + thin;
        seen(
            ready(
                Self::new("air", density, &parts, 85.7),
                [0.1091, 3.3994, 1.7418 + shift, 4.2759 + shift, c, 0.0],
            ),
            |nm| optics::air(nm, density / 1.225e-3),
        )
    }

    pub fn liquid_hydrogen() -> Self {
        ready(
            Self::new("liquid hydrogen", 0.0708, &[(1, 1.0)], 21.8),
            [0.1348, 5.6249, 0.4400, 1.8856, 3.0977, 0.0],
        )
    }

    pub fn lead() -> Self {
        ready(
            Self::new("lead", 11.35, &[(82, 1.0)], 823.0),
            [0.0936, 3.1608, 0.3776, 3.8073, 6.2018, 0.14],
        )
    }

    pub fn iron() -> Self {
        ready(
            Self::new("iron", 7.874, &[(26, 1.0)], 286.0),
            [0.1468, 2.9632, -0.0012, 3.1531, 4.2911, 0.12],
        )
    }

    pub fn copper() -> Self {
        ready(
            Self::new("copper", 8.96, &[(29, 1.0)], 322.0),
            [0.1434, 2.9044, -0.0254, 3.2792, 4.4190, 0.08],
        )
    }

    pub fn tungsten() -> Self {
        ready(
            Self::new("tungsten", 19.3, &[(74, 1.0)], 727.0),
            [0.1551, 2.8447, 0.2167, 3.4960, 5.4059, 0.14],
        )
    }

    pub fn aluminium() -> Self {
        ready(
            Self::new("aluminium", 2.699, &[(13, 1.0)], 166.0),
            [0.0802, 3.6345, 0.1708, 3.0127, 4.2395, 0.12],
        )
    }

    pub fn quartz() -> Self {
        let quartz = Self::molecule("quartz", 2.2, &[(14, 1.0), (8, 2.0)], 139.2);
        seen(
            ready(quartz, [0.0841, 3.5064, 0.1500, 3.0140, 4.0560, 0.0]),
            optics::quartz,
        )
    }

    /// Sodium iodide with a bit of thallium, the crystal of most gamma detectors.
    pub fn sodium_iodide() -> Self {
        let salt = Self::molecule("sodium iodide", 3.667, &[(11, 1.0), (53, 1.0)], 452.0);
        seen(
            ready(salt, [0.1252, 3.0398, 0.1203, 3.5920, 6.0572, 0.0]),
            |nm| optics::clear(nm, 1.775, 1.837, 0.3, 320.0),
        )
        .with_flash(Flash {
            photons: 38_000.0,
            wavelength: [415.0, 30.0],
            times: [245.0, 245.0],
            share: 1.0,
            uneven: 0.025,
        })
    }

    /// The crystal of the calorimeter of CMS.
    pub fn lead_tungstate() -> Self {
        let atoms = [(82, 1.0), (74, 1.0), (8, 4.0)];
        let crystal = Self::molecule("lead tungstate", 8.3, &atoms, 600.7);
        seen(
            ready(crystal, [0.2276, 3.0, 0.4068, 3.0023, 5.8528, 0.0]),
            |nm| optics::clear(nm, 2.2, 2.3, 0.5, 340.0),
        )
        .with_flash(Flash {
            photons: 120.0,
            wavelength: [425.0, 35.0],
            times: [10.0, 30.0],
            share: 0.2,
            uneven: 0.0,
        })
    }

    /// Lutetium oxyorthosilicate, the crystal of PET scanners.
    pub fn lso() -> Self {
        let atoms = [(71, 2.0), (14, 1.0), (8, 5.0)];
        seen(
            ready(
                Self::molecule("lutetium oxyorthosilicate", 7.4, &atoms, 472.0),
                [0.2062, 3.0, 0.2732, 3.0, 5.4394, 0.0],
            ),
            |nm| optics::clear(nm, 1.81, 1.84, 0.5, 370.0),
        )
        .with_flash(Flash {
            photons: 30_000.0,
            wavelength: [420.0, 30.0],
            times: [40.0, 40.0],
            share: 1.0,
            uneven: 0.04,
        })
    }

    /// The needles in the panels of X-ray machines.
    pub fn caesium_iodide() -> Self {
        Self::molecule("caesium iodide", 4.51, &[(55, 1.0), (53, 1.0)], 553.1)
            .expect("the numbers are fine")
    }

    pub fn gold() -> Self {
        Self::new("gold", 19.32, &[(79, 1.0)], 790.0).expect("the numbers are fine")
    }

    /// Polyethylene.
    pub fn plastic() -> Self {
        Self::molecule("plastic", 0.94, &[(6, 1.0), (1, 2.0)], 57.4).expect("the numbers are fine")
    }

    /// Clear plastic that flashes.
    pub fn scintillating_plastic() -> Self {
        let plastic = Self::molecule("scintillating plastic", 1.032, &[(6, 9.0), (1, 10.0)], 64.7);
        seen(
            ready(plastic, [0.1610, 3.2393, 0.1464, 2.4855, 3.1997, 0.0]),
            |nm| optics::clear(nm, 1.58, 1.61, 0.4, 390.0),
        )
        .with_flash(Flash {
            photons: 10_000.0,
            wavelength: [425.0, 20.0],
            times: [2.4, 2.4],
            share: 1.0,
            uneven: 0.0,
        })
    }

    /// Muscle and other soft parts of a body (ICRU 44).
    pub fn soft_tissue() -> Self {
        Self::new(
            "soft tissue",
            1.06,
            &[
                (1, 0.102),
                (6, 0.143),
                (7, 0.034),
                (8, 0.708),
                (11, 0.002),
                (15, 0.003),
                (16, 0.003),
                (17, 0.002),
                (19, 0.003),
            ],
            74.7,
        )
        .expect("the numbers are fine")
    }

    /// Fat (ICRU 44).
    pub fn fat() -> Self {
        Self::new(
            "fat",
            0.95,
            &[
                (1, 0.114),
                (6, 0.598),
                (7, 0.007),
                (8, 0.278),
                (11, 0.001),
                (16, 0.001),
                (17, 0.001),
            ],
            64.8,
        )
        .expect("the numbers are fine")
    }

    /// The hard outer part of a bone (ICRU 44).
    pub fn bone() -> Self {
        Self::new(
            "bone",
            1.92,
            &[
                (1, 0.034),
                (6, 0.155),
                (7, 0.042),
                (8, 0.435),
                (11, 0.001),
                (12, 0.002),
                (15, 0.103),
                (16, 0.003),
                (20, 0.225),
            ],
            112.0,
        )
        .expect("the numbers are fine")
    }

    /// The spongy inside of a bone: a third bone and two thirds soft.
    pub fn spongy_bone() -> Self {
        let (hard, soft) = (Self::bone(), Self::soft_tissue());
        let mut parts: Vec<(u32, f64)> = hard.parts.iter().map(|&(z, w)| (z, 0.35 * w)).collect();
        for &(z, w) in &soft.parts {
            match parts.iter_mut().find(|part| part.0 == z) {
                Some(part) => part.1 += 0.65 * w,
                None => parts.push((z, 0.65 * w)),
            }
        }
        Self::new("spongy bone", 1.18, &parts, 80.0).expect("the numbers are fine")
    }

    /// Any metal or other single element at its density \[g/cm³\].
    ///
    /// # Errors
    ///
    /// The same as for [`Self::new`].
    pub fn element(name: &str, number: u32, density: f64) -> Result<Self, RadiationError> {
        Self::new(name, density, &[(number, 1.0)], 0.0)
    }
}
