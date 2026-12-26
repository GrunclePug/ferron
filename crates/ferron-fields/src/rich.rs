//! Matter that does more to light than slow it down: atoms that give it energy, an index that grows
//! with the light in it, matter that changes while light is inside, and matter with a direction.

use std::f64::consts::TAU;

use ferron_core::glam::Vec3;

use crate::error::{check, check_not_negative, check_positive};
use crate::lattice::MOMENTS;
use crate::maxwell::Pole;
use crate::{Envelope, FieldError, Signal};

/// Clear matter that does more than slow light down. Start with [`Rich::glass`] and fill in what it
/// can do.
///
/// A cell on the edge of a shape gets a part of it. Where two kinds of rich matter touch, only one of
/// them counts on the edges of cells between them.
#[derive(Clone, Debug, PartialEq)]
pub struct Rich {
    /// The permittivity of everything that isn't in the other fields, for very fast waves.
    pub permittivity: f32,
    /// The conductivity divided by the permittivity of empty space, as an inverse time.
    pub conductivity: f32,
    /// What makes the permittivity depend on the frequency.
    pub poles: Vec<Pole>,
    /// The same for the permeability.
    ///
    /// Where it changes its sign at a surface, so do the slopes of the electric field. Use
    /// [`Stencil::Simple`](crate::Stencil::Simple) for such matter: a wide stencil reaches across the
    /// surface.
    pub magnetic: Vec<Pole>,
    /// Atoms that can give energy to light, or take it.
    pub atoms: Option<Atoms>,
    /// How much polarisation the square of the electric field makes along each axis, in 2D also
    /// along the third one. It makes light of twice the frequency.
    ///
    /// The matter has to stay clear: twice this times the field has to be less than the permittivity.
    pub square: [f32; 3],
    /// By how much the permittivity grows with the square of the electric field at that moment
    /// (Kerr). It is `8 / 3` times the index times the growth of the index for light with an
    /// amplitude of 1, because light that goes up and down has a mean of the fourth power of 3/8.
    ///
    /// If it is below 0, the field has to stay so weak that the permittivity stays above 0.
    pub kerr: f32,
    /// A part of the same that comes late, because atoms have to move (Raman).
    pub late: Option<Late>,
    /// How the permittivity changes in time.
    pub changes: Vec<Change>,
    /// Which way the axes of the matter point, for [`Rich::electric`] and [`Rich::permeable`].
    ///
    /// Keep such matter out of open edges. If its axes are slanted against those of the grid, some
    /// waves in it carry their energy against the way of their crests, and they grow in there.
    pub grain: Grain,
    /// Poles that differ along the axes of the matter.
    pub electric: Vec<Slant>,
    /// The same for the magnetic field.
    pub permeable: Vec<Slant>,
}

impl Rich {
    /// Clear glass with this index, which does nothing else yet.
    pub fn glass(index: f32) -> Self {
        Self {
            permittivity: index * index,
            conductivity: 0.0,
            poles: vec![],
            magnetic: vec![],
            atoms: None,
            square: [0.0; 3],
            kerr: 0.0,
            late: None,
            changes: vec![],
            grain: Grain::Along {
                first: Vec3::X,
                third: Vec3::Z,
            },
            electric: vec![],
            permeable: vec![],
        }
    }

    /// Matter that has this permittivity and permeability along its three axes for light of a
    /// `frequency`, in turns for each unit of time.
    ///
    /// Nothing has a permittivity below 1 for all frequencies, because then light would be too fast.
    /// So these are from free charges (Drude) along the axes where they are below 1, and from bound
    /// ones that swing 4 times as fast (Lorentz) where they are above. They don't take energy.
    pub fn tensor(
        grain: Grain,
        permittivity: [f64; 3],
        permeability: [f64; 3],
        frequency: f64,
    ) -> Self {
        let [electric, permeable] = [permittivity, permeability].map(|along| {
            let turn = TAU * frequency;
            let free = along.map(|value| (1.0 - value).max(0.0) * turn * turn);
            const FAST: f64 = 4.0;
            let bound = along.map(|value| (value - 1.0).max(0.0) * (1.0 - 1.0 / (FAST * FAST)));
            let mut slants = vec![];
            if free.iter().any(|&strength| strength > 0.0) {
                slants.push(Slant {
                    strengths: free.map(|x| x as f32),
                    frequency: 0.0,
                    friction: 0.0,
                });
            }
            if bound.iter().any(|&strength| strength > 0.0) {
                slants.push(Slant {
                    strengths: bound.map(|x| x as f32),
                    frequency: (FAST * frequency) as f32,
                    friction: 0.0,
                });
            }
            slants
        });
        Self {
            grain,
            electric,
            permeable,
            ..Self::glass(1.0)
        }
    }

    /// The permittivity while light is weak and before anything changes, with bound charges, for
    /// choosing the weights of slopes.
    pub(crate) fn usual(&self) -> f64 {
        let bound = self.poles.iter().map(Pole::bound);
        f64::from(self.permittivity) + bound.sum::<f64>()
    }

    /// The lowest permittivity that changes lead to.
    pub(crate) fn lowest(&self) -> f64 {
        let less = self.changes.iter().map(Change::least);
        f64::from(self.permittivity) + less.sum::<f64>()
    }

    /// At most the square of how fast the poles swing, in radians.
    pub(crate) fn stiffness(&self) -> f64 {
        let lowest = self.lowest();
        let poles = self.poles.iter().map(|pole| {
            let [strength, _, stiffness] = pole.numbers();
            strength / lowest + stiffness
        });
        let magnetic = self.magnetic.iter().map(|pole| {
            let [strength, _, stiffness] = pole.numbers();
            strength + stiffness
        });
        let atoms = self.atoms.iter().map(|atoms| {
            let [strength, _, stiffness] = atoms.pole().numbers();
            strength / lowest + stiffness
        });
        let slants = |slants: &[Slant], base: f64| -> f64 {
            let each = slants.iter().map(|slant| {
                let [strengths, [_, stiffness, _]] = slant.numbers();
                strengths.iter().copied().fold(0.0, f64::max) / base + stiffness
            });
            each.sum()
        };
        poles.sum::<f64>()
            + magnetic.sum::<f64>()
            + atoms.sum::<f64>()
            + slants(&self.electric, lowest)
            + slants(&self.permeable, 1.0)
    }

    pub(crate) fn check(&self) -> Result<(), FieldError> {
        check_positive("a permittivity", self.permittivity)?;
        check_not_negative("a conductivity", self.conductivity)?;
        for poles in [&self.poles, &self.magnetic] {
            let few = poles.len() <= 4;
            check("the number of poles", poles.len() as u32, few, "at most 4")?;
            poles.iter().try_for_each(Pole::check)?;
        }
        for (name, value) in [
            ("the square of a material", self.square[0]),
            ("the square of a material", self.square[1]),
            ("the square of a material", self.square[2]),
            ("the third power of a material", self.kerr),
        ] {
            check(name, value, value.is_finite(), "a number")?;
        }
        if let Some(atoms) = &self.atoms {
            atoms.check()?;
        }
        if let Some(late) = &self.late {
            check_positive("the strength of what is late", late.strength)?;
            check_positive("the frequency of what is late", late.frequency)?;
            check_not_negative("the friction of what is late", late.friction)?;
        }
        let many = self.changes.len();
        check("the number of changes", many as u32, many <= 4, "at most 4")?;
        for change in &self.changes {
            check("a change", change.by, change.by.is_finite(), "a number")?;
            let ok = change.delay.is_finite();
            check("the delay of a change", change.delay.x, ok, "a number")?;
        }
        let lowest = self.lowest();
        check("the lowest permittivity", lowest, lowest > 0.0, "above 0")?;
        self.grain.check()?;
        for slants in [&self.electric, &self.permeable] {
            let few = slants.len() <= 4;
            check("the number of poles", slants.len() as u32, few, "at most 4")?;
            for slant in slants {
                for strength in slant.strengths {
                    check_not_negative("the strength of a pole", strength)?;
                }
                check_not_negative("the frequency of a pole", slant.frequency)?;
                check_not_negative("the friction of a pole", slant.friction)?;
            }
        }
        Ok(())
    }

    /// Its rows for the shader, in the order of `traits`.
    pub(crate) fn rows(&self, traits: &Traits, scales: &Scales, moments: &mut Vec<Signal>) -> Rows {
        let step = scales.step;
        let mut rows = Rows::default();
        let pole = |pole: &Pole| {
            let [strength, friction, stiffness] = pole.numbers();
            let square = step * step;
            [strength * square, friction * step, stiffness * square, 0.0]
        };
        rows.push([
            f64::from(self.permittivity),
            f64::from(self.conductivity) * step,
            1.0,
            0.0,
        ]);
        rows.fill(traits.poles, self.poles.iter().map(pole));
        rows.fill(traits.magnetic, self.magnetic.iter().map(pole));
        if traits.atoms {
            let atoms = self.atoms.iter().flat_map(|atoms| atoms.rows(scales));
            rows.fill(3, atoms);
        }
        if traits.bends {
            let [x, y, z] = self.square.map(f64::from);
            rows.push([x, y, z, f64::from(self.kerr)]);
        }
        if traits.late {
            rows.fill(
                1,
                self.late.iter().map(|late| {
                    let turn = TAU * f64::from(late.frequency) * step;
                    let friction = f64::from(late.friction) * step;
                    [f64::from(late.strength), friction, turn * turn, 0.0]
                }),
            );
        } else if traits.bends {
            rows.push([0.0; 4]);
        }
        rows.fill(
            2 * traits.changes,
            self.changes.iter().flat_map(|change| {
                let number = moments.len();
                moments.push(change.signal);
                let (width, burst) = match change.signal.envelope {
                    Envelope::Steady { rise } => (rise, 0.0),
                    Envelope::Burst { length, .. } => (length, 1.0),
                };
                let delay = change
                    .delay
                    .to_array()
                    .map(|x| f64::from(x) * scales.spacing);
                [
                    [
                        f64::from(change.by),
                        f64::from(change.signal.frequency),
                        f64::from(width.max(1e-12)),
                        burst,
                    ],
                    [delay[0], delay[1], delay[2], number as f64],
                ]
            }),
        );
        if traits.slants != [0; 2] {
            rows.fill(3, self.grain.rows(scales));
            for (many, slants) in traits.slants.iter().zip([&self.electric, &self.permeable]) {
                rows.fill(
                    2 * many,
                    slants.iter().flat_map(|slant| {
                        let [[x, y, z], [friction, stiffness, _]] = slant.numbers();
                        let square = step * step;
                        [
                            [x * square, y * square, z * square, stiffness * square],
                            [friction * step, 0.0, 0.0, 0.0],
                        ]
                    }),
                );
            }
        }
        rows
    }
}

/// Atoms with four levels, spread evenly. A pump lifts them from level 0 to level 3. From there they
/// fall to level 2, where they stay for a while, to level 1 and back to level 0. Light makes them jump
/// between levels 1 and 2: up if it finds them in level 1, and down in step with the light if it finds
/// them in level 2, which makes it stronger.
///
/// An equal share of the atoms swings along each axis that the electric field has.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Atoms {
    /// How often light has to swing to make them jump, in turns for each unit of time.
    pub frequency: f32,
    /// How wide the line is at half its height, in radians for each unit of time.
    pub width: f32,
    /// What they would add to the permittivity for slow waves if all were in level 1, as in
    /// [`Pole::Lorentz`]. It decides how much they give or take.
    pub strength: f32,
    /// How much energy there is in each unit of volume if all are in level 2. The stronger light is
    /// compared with this, the sooner it uses them up.
    pub energy: f32,
    /// How many there are in each unit of volume. One that falls gives off a wave of its own at a
    /// random moment, and the fewer there are, the more that matters. With infinity there is no such
    /// noise.
    pub density: f32,
    /// How often an atom in level 0 is lifted to level 3, for each unit of time.
    pub pump: f32,
    /// How long atoms stay in levels 3, 2 and 1 by themselves, on average.
    pub stays: [f32; 3],
    /// Whether they have only levels 1 and 2 and rest in level 1, where they stay. Then they take
    /// light, until it is so strong that half of them are in level 2.
    pub two: bool,
    /// For what is random.
    pub seed: u32,
}

impl Atoms {
    /// The pole that they are to light when all are in level 1.
    pub fn pole(&self) -> Pole {
        Pole::Lorentz {
            strength: self.strength,
            frequency: self.frequency,
            friction: self.width,
        }
    }

    fn check(&self) -> Result<(), FieldError> {
        check_positive("the strength of atoms", self.strength)?;
        check_positive("the frequency of atoms", self.frequency)?;
        check_positive("the width of a line", self.width)?;
        check_positive("the energy of atoms", self.energy)?;
        check(
            "the density of atoms",
            self.density,
            self.density > 0.0,
            "above 0",
        )?;
        check_not_negative("the pump", self.pump)?;
        for time in self.stays {
            check("the time in a level", time, time > 0.0, "above 0")?;
        }
        Ok(())
    }

    fn rows(&self, scales: &Scales) -> [[f64; 4]; 3] {
        let step = scales.step;
        let [strength, friction, stiffness] = self.pole().numbers();
        let strength = strength * step * step;
        // The energy that one atom gives, spread over a cell.
        let one = f64::from(self.energy) / (f64::from(self.density) * scales.volume);
        // In balance with matter as warm as the levels say, each way to swing has the energy
        // `one * n2 / (n1 - n2)`. This much of a random push keeps it there. A number from 0 to 1 has
        // a variance of 1/12.
        let noise = libm::sqrt(12.0 * 2.0 * friction * step * strength * one);
        let mut rates = self.stays.map(|time| step / f64::from(time));
        if self.two {
            // There is nothing below level 1.
            rates[2] = 0.0;
        }
        // Each axis has its share of them.
        let energy = f64::from(self.energy) / scales.parts as f64;
        let rest = if self.two { 1.0 } else { 0.0 };
        [
            [strength, friction * step, stiffness * step * step, noise],
            [f64::from(self.pump) * step, rates[0], rates[1], rates[2]],
            [
                1.0 / energy,
                rest,
                f64::from(self.seed >> 16),
                f64::from(self.seed & 0xffff),
            ],
        ]
    }
}

/// How the index follows the brightness of light with a delay.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Late {
    /// What it adds to [`Rich::kerr`] for light that stays the same.
    pub strength: f32,
    /// How often the atoms swing, in turns for each unit of time.
    pub frequency: f32,
    /// How fast that fades, as an inverse time.
    pub friction: f32,
}

/// Something that adds to the permittivity over time. Neither the displacement field nor the
/// magnetic one jumps when it does, so light keeps its momentum, but not its energy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Change {
    /// How much, when the signal is 1.
    pub by: f32,
    /// What it does over time. With a frequency of 0 and a phase of 0.25, it is the envelope alone.
    pub signal: Signal,
    /// How much later it comes for each unit of length along the axes. With zeros it comes everywhere
    /// at once. The change goes on at the speed that is the inverse of this.
    pub delay: Vec3,
}

impl Change {
    /// A change everywhere at once that stays. It takes the time `rise`, and `start` is when it
    /// begins.
    pub fn jump(by: f32, start: f32, rise: f32) -> Self {
        Self {
            by,
            signal: Signal {
                frequency: 0.0,
                phase: 0.25,
                start,
                envelope: Envelope::Steady { rise },
            },
            delay: Vec3::ZERO,
        }
    }

    /// Up and down everywhere at once, so many times in a unit of time.
    pub fn swing(by: f32, frequency: f32) -> Self {
        Self {
            by,
            signal: Signal::tone(frequency),
            delay: Vec3::ZERO,
        }
    }

    /// Waves that go through the matter and are everywhere from the start: so many times up and down in
    /// a unit of time, and in a unit of length along each axis.
    pub fn waves(by: f32, frequency: f32, along: Vec3) -> Self {
        Self {
            by,
            signal: Signal {
                // So long ago that they have got as far as this many waves.
                start: -10_000.0 / frequency,
                ..Signal::tone(frequency)
            },
            delay: along / frequency,
        }
    }

    /// At most how much it takes from the permittivity, as a number that isn't above 0.
    fn least(&self) -> f64 {
        let by = f64::from(self.by);
        if self.signal.frequency == 0.0 {
            (by * libm::sin(TAU * f64::from(self.signal.phase))).min(0.0)
        } else {
            -by.abs()
        }
    }
}

/// Which way the three axes of matter point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Grain {
    /// The same way everywhere. Any lengths. The second axis is across both.
    Along {
        /// The first axis.
        first: Vec3,
        /// The third one, across the first.
        third: Vec3,
    },
    /// The first axis points away from a line, the second around it, and the third along it.
    Around {
        /// A point on the line.
        centre: Vec3,
        /// The way of the line.
        axis: Vec3,
    },
    /// The first axis points away from a point. The other two can't be told apart.
    From {
        /// The point.
        centre: Vec3,
    },
}

impl Grain {
    fn check(&self) -> Result<(), FieldError> {
        let (centre, axis, across) = match *self {
            Self::Along { first, third } => (Vec3::ZERO, third, third.cross(first).length()),
            Self::Around { centre, axis } => (centre, axis, 1.0),
            Self::From { centre } => (centre, Vec3::X, 1.0),
        };
        check_positive("the length of an axis of matter", axis.length())?;
        check_positive("what is between two axes of matter", across)?;
        let place = centre.length();
        check("the centre of matter", place, place.is_finite(), "a number")
    }

    fn rows(&self, scales: &Scales) -> [[f64; 4]; 3] {
        let cells = |centre: Vec3| centre.to_array().map(|x| f64::from(x) / scales.spacing);
        let long = |v: [f64; 3]| [v[0], v[1], v[2], 0.0];
        let unit = |v: Vec3| crate::source::unit(v.to_array().map(f64::from));
        match *self {
            Self::Along { first, third } => {
                let third = unit(third);
                let first = first.to_array().map(f64::from);
                let along = crate::source::dot(first, third);
                let first = std::array::from_fn(|i| first[i] - along * third[i]);
                [[0.0; 4], long(crate::source::unit(first)), long(third)]
            }
            Self::Around { centre, axis } => {
                let [x, y, z] = cells(centre);
                let axis = unit(axis);
                // For the line itself.
                let other = if axis[2].abs() < 0.9 {
                    Vec3::Z
                } else {
                    Vec3::X
                };
                let across = crate::source::cross(unit(other), axis);
                [
                    [1.0, x, y, z],
                    long(crate::source::unit(across)),
                    long(axis),
                ]
            }
            Self::From { centre } => {
                let [x, y, z] = cells(centre);
                [[2.0, x, y, z], [1.0, 0.0, 0.0, 0.0], [0.0; 4]]
            }
        }
    }
}

/// A pole that isn't the same along the three axes of the matter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slant {
    /// How strong it is along each of them. Without a frequency, these are the squares of the plasma
    /// frequencies in radians for each unit of time. With one, they are what it adds to the
    /// permittivity or the permeability for slow waves.
    pub strengths: [f32; 3],
    /// How often it swings, in turns for each unit of time, or 0 for free charges.
    pub frequency: f32,
    /// How fast it loses its speed, as an inverse time.
    pub friction: f32,
}

impl Slant {
    /// The strengths, then the friction and the stiffness.
    fn numbers(&self) -> [[f64; 3]; 2] {
        let turn = TAU * f64::from(self.frequency);
        let stiffness = turn * turn;
        let scale = if stiffness > 0.0 { stiffness } else { 1.0 };
        [
            self.strengths.map(|x| f64::from(x) * scale),
            [f64::from(self.friction), stiffness, 0.0],
        ]
    }
}

/// What turns the settings into numbers for each step and cell.
pub(crate) struct Scales {
    pub step: f64,
    pub spacing: f64,
    /// Of a cell.
    pub volume: f64,
    /// How many parts the electric field has.
    pub parts: usize,
}

/// The rows of a material.
#[derive(Default)]
pub(crate) struct Rows(Vec<[f32; 4]>);

impl Rows {
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    /// With zeros up to `many` rows.
    pub(crate) fn padded(mut self, many: usize) -> Vec<[f32; 4]> {
        self.0.resize(many, [0.0; 4]);
        self.0
    }

    pub(crate) fn push(&mut self, row: [f64; 4]) {
        self.0.push(row.map(|x| x as f32));
    }

    /// These rows, and zeros up to `many`.
    fn fill(&mut self, many: usize, rows: impl IntoIterator<Item = [f64; 4]>) {
        let end = self.0.len() + many;
        rows.into_iter().for_each(|row| self.push(row));
        self.0.resize(end, [0.0; 4]);
    }
}

/// What the shaders have to be able to do for all materials together.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Traits {
    /// Whether there is any rich matter.
    pub rich: bool,
    /// The highest number of electric poles that a material has.
    pub poles: usize,
    pub magnetic: usize,
    pub atoms: bool,
    pub noise: bool,
    /// Whether light changes how matter polarises.
    pub bends: bool,
    /// Whether the parts of the field change the index for each other.
    pub crossed: bool,
    pub late: bool,
    pub changes: usize,
    /// The changes of all materials.
    pub changing: usize,
    /// Electric and magnetic.
    pub slants: [usize; 2],
}

impl Traits {
    /// Add what a material needs. `parts` is how many the electric field has.
    pub(crate) fn add(&mut self, rich: &Rich, parts: usize) {
        self.rich = true;
        self.poles = self.poles.max(rich.poles.len());
        self.magnetic = self.magnetic.max(rich.magnetic.len());
        self.atoms |= rich.atoms.is_some();
        self.noise |= rich.atoms.is_some_and(|atoms| atoms.density.is_finite());
        let any = rich.kerr != 0.0 || rich.late.is_some();
        self.bends |= any || rich.square != [0.0; 3];
        self.crossed |= any && parts > 1;
        self.late |= rich.late.is_some();
        self.changes = self.changes.max(rich.changes.len());
        self.changing += rich.changes.len();
        for (many, slants) in self
            .slants
            .iter_mut()
            .zip([&rich.electric, &rich.permeable])
        {
            *many = (*many).max(slants.len());
        }
    }

    /// Which of these values is the first for the levels of atoms.
    pub(crate) fn levels_at(&self, parts: [u32; 2]) -> u32 {
        self.places(parts)[1] + 2 * parts[0]
    }

    /// Values for each cell besides the fields, if they have this many electric and magnetic parts.
    pub(crate) fn values(&self, [electric, magnetic]: [u32; 2]) -> u32 {
        self.places([electric, magnetic])[5]
    }

    /// Where magnetic poles, atoms, what is late, crossed parts and poles with a direction start, and
    /// how many values there are.
    fn places(&self, [electric, magnetic]: [u32; 2]) -> [u32; 6] {
        let some = |there: bool, many: u32| if there { many * electric } else { 0 };
        let sizes = [
            2 * self.poles as u32 * electric,
            2 * self.magnetic as u32 * magnetic,
            some(self.atoms, 5),
            some(self.late, 2),
            some(self.crossed, 2),
            2 * (self.slants[0] as u32 * electric + self.slants[1] as u32 * magnetic),
        ];
        let mut end = 0;
        sizes.map(|size| {
            end += size;
            end
        })
    }

    /// Names for `rich.wgsl`.
    pub(crate) fn names(&self, parts: [u32; 2]) -> String {
        let [magnetic_at, atoms_at, late_at, crossed_at, slants_at, _] = self.places(parts);
        let mut row = 1 + self.poles;
        let mut next = |many: usize| {
            let own = row;
            row += many;
            own
        };
        let magnetic_row = next(self.magnetic);
        let atoms_row = next(if self.atoms { 3 } else { 0 });
        let bend_row = next(if self.bends { 2 } else { 0 });
        let change_row = next(2 * self.changes);
        let slants = self.slants[0] + self.slants[1];
        let grain_row = next(if slants > 0 { 3 } else { 0 });
        let slant_row = next(2 * slants);
        let rows = next(0);
        format!(
            "const ROWS: u32 = {rows}u;\n\
             const MAGNETIC_ROW: u32 = {magnetic_row}u;\n\
             const ATOMS_ROW: u32 = {atoms_row}u;\n\
             const BEND_ROW: u32 = {bend_row}u;\n\
             const CHANGE_ROW: u32 = {change_row}u;\n\
             const GRAIN_ROW: u32 = {grain_row}u;\n\
             const SLANT_ROW: u32 = {slant_row}u;\n\
             const MAGNETIC_AT: u32 = {magnetic_at}u;\n\
             const ATOMS_AT: u32 = {atoms_at}u;\n\
             const LATE_AT: u32 = {late_at}u;\n\
             const CROSSED_AT: u32 = {crossed_at}u;\n\
             const SLANTS_AT: u32 = {slants_at}u;\n\
             const MAGNETICS: u32 = {}u;\n\
             const ATOMS: bool = {};\n\
             const NOISE: bool = {};\n\
             const BENDS: bool = {};\n\
             const CROSSED: bool = {};\n\
             const LATE: bool = {};\n\
             const CHANGES: u32 = {}u;\n\
             const CHANGING: u32 = {}u;\n\
             const MOMENTS: u32 = {}u;\n\
             const SLANTS = vec2<u32>({}u, {}u);\n",
            self.magnetic,
            self.atoms,
            self.noise,
            self.bends,
            self.crossed,
            self.late,
            self.changes,
            self.changing,
            MOMENTS as usize * self.changing.max(1),
            self.slants[0],
            self.slants[1],
        )
    }
}
