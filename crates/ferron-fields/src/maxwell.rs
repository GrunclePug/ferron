//! Light and all other electromagnetic waves: the electric and the magnetic field, after Yee
//! (1966).
//!
//! Both fields are in the same unit, so that they are as strong as each other in empty space. The
//! speed of light is a setting, which decides about the units of length and time.

use std::f64::consts::TAU;

use ferron_core::Dim;
use ferron_core::glam::Vec3;
use ferron_gpu::GpuContext;

use crate::error::{check, check_not_negative, check_positive};
use crate::force::{Cage, RawCage};
use crate::gauge::{Gate, Meter};
use crate::lattice::{Kind, Lattice, Rules, Step, check_edges, layers};
use crate::rich::{Rows, Scales, Traits};
use crate::sound::check_materials;
use crate::source::{Beam, Ground, cross, dot, unit, wide};
use crate::{Edge, FieldError, Layer, Map, Rich, Signal, Stencil, Weights};

/// A way in which charges in a material follow the electric field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pole {
    /// Free ones, as in metals (Drude).
    Drude {
        /// The plasma frequency, in turns for each unit of time. Slower waves can't get in.
        plasma: f32,
        /// How fast they lose their speed, as an inverse time.
        friction: f32,
    },
    /// Bound ones, as in glass, that swing back (Lorentz).
    Lorentz {
        /// How much they add to the permittivity for slow waves.
        strength: f32,
        /// How often they swing, in turns for each unit of time.
        frequency: f32,
        /// How fast they lose their speed, as an inverse time.
        friction: f32,
    },
}

/// What a cell is filled with.
#[derive(Clone, Debug, PartialEq)]
pub enum Matter {
    /// Something that light can go into.
    Clear {
        /// The permittivity compared with that of empty space: the square of the index of
        /// refraction. With poles, that for very fast waves.
        permittivity: f32,
        /// The conductivity divided by the permittivity of empty space, as an inverse time.
        conductivity: f32,
        /// What makes the permittivity depend on the frequency.
        poles: Vec<Pole>,
    },
    /// A perfect conductor. Light bounces off, and there is no field in it.
    Metal,
    /// Something clear that does more: it gives light energy, or changes with it or in time, or has a
    /// direction. A simulation without any doesn't pay for it.
    Rich(Box<Rich>),
}

impl From<Rich> for Matter {
    fn from(rich: Rich) -> Self {
        Self::Rich(Box::new(rich))
    }
}

impl Matter {
    /// Empty space.
    pub fn empty() -> Self {
        Self::glass(1.0)
    }

    /// Something clear with this index of refraction for all colours.
    pub fn glass(index: f32) -> Self {
        Self::Clear {
            permittivity: index * index,
            conductivity: 0.0,
            poles: vec![],
        }
    }

    /// The permittivity for waves of a frequency in turns for each unit of time: its real part,
    /// and its imaginary part, which is above 0 if waves fade away. For [`Matter::Rich`] it is that
    /// of weak light before anything changes, without the atoms and without poles that have a
    /// direction.
    pub fn permittivity(&self, frequency: f64) -> [f64; 2] {
        let (permittivity, conductivity, poles) = match self {
            Self::Clear {
                permittivity,
                conductivity,
                poles,
            } => (permittivity, conductivity, poles),
            Self::Rich(rich) => (&rich.permittivity, &rich.conductivity, &rich.poles),
            Self::Metal => return [f64::NEG_INFINITY, 0.0],
        };
        let w = TAU * frequency;
        let mut sum = [f64::from(*permittivity), f64::from(*conductivity) / w];
        for pole in poles {
            let [strength, friction, stiffness] = pole.numbers();
            // strength / (stiffness - w^2 - i friction w)
            let [real, imaginary] = [stiffness - w * w, -friction * w];
            let square = real * real + imaginary * imaginary;
            sum[0] += strength * real / square;
            sum[1] -= strength * imaginary / square;
        }
        sum
    }

    /// The permittivity that decides how fast most waves go, for choosing the weights of slopes.
    fn usual(&self) -> Option<f64> {
        match self {
            Self::Clear {
                permittivity,
                poles,
                ..
            } => {
                let bound = poles.iter().map(Pole::bound);
                Some(f64::from(*permittivity) + bound.sum::<f64>())
            }
            Self::Rich(rich) => Some(rich.usual()),
            Self::Metal => None,
        }
    }

    fn check(&self) -> Result<(), FieldError> {
        match self {
            Self::Clear {
                permittivity,
                conductivity,
                poles,
            } => {
                check_positive("a permittivity", *permittivity)?;
                check_not_negative("a conductivity", *conductivity)?;
                let few = poles.len() <= 4;
                check("the number of poles", poles.len() as u32, few, "at most 4")?;
                poles.iter().try_for_each(Pole::check)
            }
            Self::Rich(rich) => rich.check(),
            Self::Metal => Ok(()),
        }
    }
}

impl Pole {
    /// The strength, the friction and the stiffness in `P'' + friction P' + stiffness P =
    /// strength E`.
    pub(crate) fn numbers(&self) -> [f64; 3] {
        let square = |frequency: f32| {
            let w = TAU * f64::from(frequency);
            w * w
        };
        match *self {
            Self::Drude { plasma, friction } => [square(plasma), f64::from(friction), 0.0],
            Self::Lorentz {
                strength,
                frequency,
                friction,
            } => {
                let stiffness = square(frequency);
                [
                    f64::from(strength) * stiffness,
                    f64::from(friction),
                    stiffness,
                ]
            }
        }
    }
}

impl Pole {
    /// What it adds to the permittivity for slow waves, if it is bound.
    pub(crate) fn bound(&self) -> f64 {
        match self {
            Self::Drude { .. } => 0.0,
            Self::Lorentz { strength, .. } => f64::from(*strength),
        }
    }

    pub(crate) fn check(&self) -> Result<(), FieldError> {
        match *self {
            Self::Drude { plasma, friction } => {
                check_positive("a plasma frequency", plasma)?;
                check_not_negative("the friction of a pole", friction)
            }
            Self::Lorentz {
                strength,
                frequency,
                friction,
            } => {
                check_positive("the strength of a pole", strength)?;
                check_positive("the frequency of a pole", frequency)?;
                check_not_negative("the friction of a pole", friction)
            }
        }
    }
}

/// Which of the fields a flat simulation has. In 3D there are always all of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Polarisation {
    /// The electric field points out of the plane, and the magnetic one lies in it.
    #[default]
    Across,
    /// The electric field lies in the plane, and the magnetic one points out of it.
    Within,
}

/// Something that makes light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaxwellSource<D: Dim> {
    /// A current in one cell, back and forth: a very short antenna.
    Dipole {
        /// Where it is.
        at: D::Vec,
        /// The way of the current. In 2D, the [`Polarisation`] decides which part of it counts.
        towards: Vec3,
        /// The current times its length, divided by the permittivity of empty space. In 2D for
        /// each unit of depth.
        moment: f32,
        /// What it does over time.
        signal: Signal,
    },
    /// A wave that goes one way. Its amplitude is that of the electric field.
    Beam {
        /// Where it starts and how it looks. That has to be a material without poles.
        beam: Beam<D>,
        /// Where the electric field points. Only the part across the beam counts, and in 2D the
        /// [`Polarisation`] decides.
        electric: Vec3,
    },
}

/// Everything about the fields but the map.
#[derive(Clone, Debug, PartialEq)]
pub struct MaxwellSettings<D: Dim> {
    /// What the numbers in the map stand for.
    pub matter: Vec<Matter>,
    /// The speed of light in empty space.
    pub light: f32,
    /// Which fields there are in 2D.
    pub polarisation: Polarisation,
    /// What is at the ends of each axis. A wall is a perfect conductor.
    pub edges: D::PerAxis<[Edge; 2]>,
    /// How open edges work.
    pub layer: Layer,
    /// How slopes are taken.
    pub stencil: Stencil,
    /// How much time a step takes.
    pub time_step: f32,
}

impl<D: Dim> MaxwellSettings<D> {
    /// These materials with open edges, a speed of light of 1, and steps that suit cells of this
    /// `spacing`.
    pub fn new(matter: Vec<Matter>, spacing: f32) -> Self {
        let mut settings = Self {
            matter,
            light: 1.0,
            polarisation: Polarisation::default(),
            edges: D::per_axis(|_| [Edge::Open; 2]),
            layer: Layer::default(),
            stencil: Stencil::default(),
            time_step: 0.0,
        };
        settings.time_step = 0.8 * settings.longest_time_step(spacing);
        settings
    }

    /// The longest time step that works for cells of this `spacing`. Shorter ones are more exact.
    pub fn longest_time_step(&self, spacing: f32) -> f32 {
        let reach = Weights::longest_step(self.stencil, D::AXES) * f64::from(spacing);
        let light = f64::from(self.light) / reach;
        // The square of the fastest swing of the field and the poles together is at most the sum
        // of theirs.
        let square = self
            .matter
            .iter()
            .filter_map(|matter| match matter {
                Matter::Clear {
                    permittivity,
                    poles,
                    ..
                } => {
                    let permittivity = f64::from(*permittivity);
                    let poles = poles.iter().map(|pole| {
                        let [strength, _, stiffness] = pole.numbers();
                        strength / permittivity + stiffness
                    });
                    Some(light * light / permittivity + poles.sum::<f64>() / 4.0)
                }
                Matter::Rich(rich) => Some(light * light / rich.lowest() + rich.stiffness() / 4.0),
                Matter::Metal => None,
            })
            .fold(0.0, f64::max);
        (0.9999 / libm::sqrt(square)) as f32
    }

    /// The weights of the slopes, which also say how exact the speed of a wave is.
    pub fn weights(&self, spacing: f32) -> Weights {
        let step = f64::from(self.time_step) * f64::from(self.light) / f64::from(spacing);
        let usual = self.matter.iter().filter_map(Matter::usual);
        let courants: Vec<f64> = usual.map(|usual| step / libm::sqrt(usual)).collect();
        Weights::fitted(self.stencil, &courants, D::AXES)
    }

    /// What the shaders have to be able to do.
    fn traits(&self) -> Traits {
        let parts = self.parts()[0].iter().flatten().count();
        let mut traits = Traits::default();
        for matter in &self.matter {
            match matter {
                Matter::Clear { poles, .. } => traits.poles = traits.poles.max(poles.len()),
                Matter::Rich(rich) => traits.add(rich, parts),
                Matter::Metal => {}
            }
        }
        traits
    }

    fn check(&self, map: &Map<D>) -> Result<(), FieldError> {
        check_positive("the speed of light", self.light)?;
        self.matter.iter().try_for_each(Matter::check)?;
        self.stencil.check()?;
        check_positive("the time step", self.time_step)?;
        let count = self.matter.len();
        let ok = (1..=256).contains(&count) && self.matter.iter().any(|m| *m != Matter::Metal);
        let range = "from 1 to 256, and not all metal";
        check("the number of materials", count as u32, ok, range)?;
        check_materials(map, count)?;
        let changing = self.traits().changing as u32;
        let range = "at most 60 in all materials together";
        check("the number of changes", changing, changing <= 60, range)?;
        let longest = self.longest_time_step(map.spacing());
        if self.time_step > longest {
            return Err(FieldError::TimeStep {
                time_step: f64::from(self.time_step),
                longest: f64::from(longest),
            });
        }
        check_edges(map, &self.edges, self.layer, self.stencil.reach())
    }

    fn rules(&self, map: &Map<D>) -> Rules {
        let step = f64::from(self.time_step);
        let spacing = f64::from(map.spacing());
        let courant = step * f64::from(self.light) / spacing;
        let traits = self.traits();
        let scales = Scales {
            step,
            spacing,
            volume: libm::pow(spacing, D::AXES as f64),
            parts: self.parts()[0].iter().flatten().count(),
        };
        let mut solid = [0; 8];
        let mut changes = vec![];
        let mut thinnest: f64 = f64::INFINITY;
        let mut each: Vec<Rows> = vec![];
        for (i, matter) in self.matter.iter().enumerate() {
            let mut rows = Rows::default();
            match matter {
                Matter::Clear {
                    permittivity,
                    conductivity,
                    poles,
                } => {
                    thinnest = thinnest.min(f64::from(*permittivity));
                    let loss = f64::from(*conductivity) * step;
                    let some = if poles.is_empty() { 0.0 } else { 1.0 };
                    rows.push([f64::from(*permittivity), loss, some, 0.0]);
                    for pole in poles {
                        let [strength, friction, stiffness] = pole.numbers();
                        rows.push([
                            strength * step * step,
                            friction * step,
                            stiffness * step * step,
                            0.0,
                        ]);
                    }
                }
                Matter::Rich(rich) => {
                    thinnest = thinnest.min(rich.lowest());
                    rows = rich.rows(&traits, &scales, &mut changes);
                }
                Matter::Metal => {
                    solid[i / 32] |= 1 << (i % 32);
                }
            }
            each.push(rows);
        }
        // All have as many rows, but those of rich matter come last.
        let most = each.iter().map(Rows::len).max().unwrap_or(0);
        let most = most.max(1 + traits.poles);
        Rules {
            materials: each
                .into_iter()
                .flat_map(|rows| rows.padded(most))
                .collect(),
            solid,
            weights: self.weights(map.spacing()),
            sides: [[0.0, 0.0, 0.0, courant as f32], [0.0; 4]],
            layers: layers(self.layer, courant / libm::sqrt(thinnest), step),
            changes,
        }
    }

    /// Where each part of the electric and the magnetic field is among the values.
    fn parts(&self) -> [[Option<u32>; 3]; 2] {
        if D::AXES == 3 {
            [[Some(0), Some(1), Some(2)], [Some(3), Some(4), Some(5)]]
        } else {
            let out = [None, None, Some(0)];
            let flat = [Some(1), Some(2), None];
            match self.polarisation {
                Polarisation::Across => [out, flat],
                Polarisation::Within => [flat, out],
            }
        }
    }

    fn kind(&self) -> Kind {
        let [electric, magnetic] = self.parts();
        let list = |parts: [Option<u32>; 3]| {
            let [x, y, z] = parts.map(|part| part.map_or("NONE".to_owned(), |i| format!("{i}u")));
            format!("array<u32, 3>({x}, {y}, {z})")
        };
        let around = |c: usize| {
            // Each part lies on edges, which touch cells along the other axes.
            let [a, b] = [1, 2].map(|next| {
                let axis = (c + next) % 3;
                if electric[c].is_some() && axis < D::AXES {
                    axis
                } else {
                    3
                }
            });
            format!("vec2({a}u, {b}u)")
        };
        let stops = |axis: usize| {
            let others = (0..3).filter(|&c| c != axis && electric[c].is_some());
            others.map(|c| 1_u32 << c).sum::<u32>()
        };
        let traits = self.traits();
        let poles = traits.poles;
        let parts = [electric, magnetic].map(|parts| parts.iter().flatten().count() as u32);
        let [electric_parts, magnetic_parts] = parts;
        let mut names = format!(
            "const NONE: u32 = 99u;\n\
             const POLES: u32 = {poles}u;\n\
             const E_PART = {};\n\
             const H_PART = {};\n\
             const E_PARTS: u32 = {electric_parts}u;\n\
             const E_FIRST: u32 = {}u;\n\
             const H_PARTS: u32 = {magnetic_parts}u;\n\
             const H_FIRST: u32 = {}u;\n\
             const SHARED: bool = {};\n\
             const AROUND = array<vec2<u32>, 3>({}, {}, {});\n\
             const WALLED = E_PART;\n\
             const STOPS = array<u32, 3>({}u, {}u, {}u);\n",
            list(electric),
            list(magnetic),
            electric.iter().flatten().min().unwrap_or(&0),
            magnetic.iter().flatten().min().unwrap_or(&0),
            poles > 0 || traits.rich,
            around(0),
            around(1),
            around(2),
            stops(0),
            stops(1),
            stops(2),
        );
        let common = Kind {
            shader: include_str!("shaders/maxwell.wgsl"),
            steps: String::new(),
            names: String::new(),
            halves: [vec![], vec![]],
            measures: vec![],
            parts: D::AXES as u32 * 3 - 3,
            poles: traits.values(parts),
            slots: 4,
        };
        if !traits.rich {
            names += &format!("const ROWS: u32 = {}u;\n", 1 + poles);
            return Kind {
                steps: include_str!("shaders/plain.wgsl").to_owned(),
                names,
                halves: [
                    vec![("push", &[0, 1, 3, 4, 5])],
                    vec![("pull", &[0, 1, 2, 3, 4, 5, 6, 7])],
                ],
                measures: vec![("", &[0, 1, 2, 3, 6, 7])],
                ..common
            };
        }
        names += &traits.names(parts);
        let mut magnetic: Vec<Step> = vec![("push", &[0, 1, 2, 3, 4, 5, 6, 7])];
        if traits.slants[1] > 0 {
            magnetic.insert(0, ("turn_magnetic", &[0, 1, 2, 6, 7]));
        }
        let mut electric: Vec<Step> = vec![("pull", &[0, 1, 2, 3, 4, 5, 6, 7, 14, 21])];
        if traits.slants[0] > 0 {
            electric.insert(0, ("turn_electric", &[0, 1, 2, 6, 7]));
        }
        if traits.crossed {
            electric.push(("settle", &[0, 1, 2, 3, 6, 7, 14, 21]));
        }
        let energy = include_str!("shaders/rich_energy.wgsl");
        let mut measures: Vec<Step> = vec![(energy, &[0, 1, 2, 3, 4, 5, 6, 7, 14, 21])];
        if traits.atoms {
            let levels = include_str!("shaders/rich_levels.wgsl");
            measures.push((levels, &[0, 2, 3, 6, 7]));
        }
        Kind {
            steps: [ferron_gpu::RANDOM, include_str!("shaders/rich.wgsl")].concat(),
            names,
            halves: [magnetic, electric],
            measures,
            ..common
        }
    }
}

/// The electric and the magnetic field on a grid.
pub struct Maxwell<D: Dim> {
    settings: MaxwellSettings<D>,
    map: Map<D>,
    lattice: Lattice,
}

impl<D: Dim> Maxwell<D> {
    /// The limits a device needs for a grid of `size` cells with these settings.
    pub fn required_limits(settings: &MaxwellSettings<D>, size: D::PerAxis<u32>) -> wgpu::Limits {
        crate::lattice::required_limits::<D>(size, &settings.kind())
    }

    /// Set up a dark place.
    ///
    /// Fails if the settings make no sense for the map, or the device doesn't meet
    /// [`Maxwell::required_limits`].
    pub fn new(
        gpu: &GpuContext,
        settings: MaxwellSettings<D>,
        map: Map<D>,
    ) -> Result<Self, FieldError> {
        settings.check(&map)?;
        let lattice = Lattice::new(
            gpu,
            &map,
            &settings.kind(),
            settings.rules(&map),
            &settings.edges,
            settings.layer,
            f64::from(settings.time_step),
        )?;
        Ok(Self {
            settings,
            map,
            lattice,
        })
    }

    /// The settings in use.
    pub fn settings(&self) -> &MaxwellSettings<D> {
        &self.settings
    }

    /// What is where.
    pub fn map(&self) -> &Map<D> {
        &self.map
    }

    /// Put other things on the grid, from the next step on. The light goes on around them.
    pub fn set_map(&mut self, map: Map<D>) -> Result<(), FieldError> {
        check_materials(&map, self.settings.matter.len())?;
        if map.size() != self.map.size() || map.spacing() != self.map.spacing() {
            return Err(FieldError::OtherSize);
        }
        self.lattice.set_cells(map.cells())?;
        self.map = map;
        Ok(())
    }

    /// Change what the materials are, from the next step on. There have to be as many as before,
    /// with as many poles at most, and what rich matter can do has to stay the same: a strength can
    /// change, but not become 0 if it is the only one.
    pub fn set_matter(&mut self, matter: Vec<Matter>) -> Result<(), FieldError> {
        let settings = MaxwellSettings {
            matter,
            ..self.settings.clone()
        };
        if settings.matter.len() != self.settings.matter.len()
            || settings.traits() != self.settings.traits()
        {
            return Err(FieldError::OtherSize);
        }
        settings.check(&self.map)?;
        self.lattice.set_rules(settings.rules(&self.map));
        self.settings = settings;
        Ok(())
    }

    /// Replace everything that makes light.
    pub fn set_sources(&mut self, gpu: &GpuContext, sources: &[MaxwellSource<D>]) {
        let ground = Ground::new(&self.map);
        let step = f64::from(self.settings.time_step);
        let light = f64::from(self.settings.light);
        let parts = self.settings.parts();
        // Where the parts of the electric and the magnetic field sit in a cell.
        let seat = |field: usize, c: usize| -> [f64; 3] {
            std::array::from_fn(|axis| {
                let on_face = (axis == c) == (field == 1);
                if on_face { 0.0 } else { 0.5 }
            })
        };
        let mut signals = vec![];
        // What adds to the magnetic field, and what adds to the electric one.
        let [mut pushes, mut pulls] = [vec![], vec![]];
        for source in sources {
            let number = signals.len() as u32;
            match source {
                MaxwellSource::Dipole {
                    at,
                    towards,
                    moment,
                    signal,
                } => {
                    signals.push(*signal);
                    let towards = unit(towards.to_array().map(f64::from));
                    let most = -f64::from(*moment) * step / self.permittivity_at(*at);
                    for c in 0..3 {
                        if let Some(part) = parts[0][c] {
                            let first = self.lattice.first(part);
                            let out = &mut pulls;
                            let most = most * towards[c];
                            ground.ball::<D>(*at, 0.0, seat(0, c), first, most, number, out);
                        }
                    }
                }
                MaxwellSource::Beam { beam, electric } => {
                    signals.push(beam.signal);
                    let slower = libm::sqrt(self.permittivity_at(beam.at));
                    let speed = light / slower;
                    let to = unit(wide::<D>(beam.towards));
                    let electric = self.across(to, *electric);
                    let magnetic = cross(to, electric);
                    let most = f64::from(beam.amplitude) * step;
                    for c in 0..3 {
                        for (field, most, out) in [
                            (0, most * speed * electric[c], &mut pulls),
                            (1, most * light * magnetic[c], &mut pushes),
                        ] {
                            if let Some(part) = parts[field][c] {
                                let first = self.lattice.first(part);
                                ground.beam(beam, seat(field, c), first, most, speed, number, out);
                            }
                        }
                    }
                }
            }
        }
        self.lattice.set_sources(gpu, signals, [pushes, pulls]);
    }

    /// The direction of the electric field in a beam that goes along `to`.
    fn across(&self, to: [f64; 3], electric: Vec3) -> [f64; 3] {
        if D::AXES == 2 {
            return match self.settings.polarisation {
                Polarisation::Across => [0.0, 0.0, 1.0],
                // So that the magnetic field points out of the plane.
                Polarisation::Within => cross([0.0, 0.0, 1.0], to),
            };
        }
        let electric = electric.to_array().map(f64::from);
        let along = dot(electric, to);
        let across = std::array::from_fn(|axis| electric[axis] - along * to[axis]);
        if dot(across, across) > 1e-12 {
            return unit(across);
        }
        // Any direction across the beam.
        let axis = if to[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        unit(cross(cross(to, axis), to))
    }

    /// The permittivity for fast waves where `at` is, or that of empty space in metal.
    fn permittivity_at(&self, at: D::Vec) -> f64 {
        let here = self.map.cell_at(at);
        let here = here.map(|cell| self.map.material(self.map.index(cell)));
        match here.map(|i| &self.settings.matter[usize::from(i)]) {
            Some(Matter::Clear { permittivity, .. }) => f64::from(*permittivity),
            Some(Matter::Rich(rich)) => f64::from(rich.permittivity),
            _ => 1.0,
        }
    }

    /// Write down one part of the electric field at some places after every step, and keep the
    /// last `samples` of them. `axis` says which part, from 0 to 2. A part that isn't simulated
    /// is taken from another one. See [`Maxwell::heard`].
    pub fn set_antennas(&mut self, gpu: &GpuContext, places: &[D::Vec], axis: usize, samples: u32) {
        let electric = self.settings.parts()[0];
        let part = electric[axis].or_else(|| electric.iter().flatten().next().copied());
        let first = self.lattice.first(part.unwrap_or(0));
        let ears: Vec<u32> = places
            .iter()
            .map(|place| first + self.map.nearest(*place))
            .collect();
        self.lattice.set_ears(gpu, &ears, samples);
    }

    /// What the antennas got: for each kept step, one `f32` for each of them. Step number `s`,
    /// counted from 1, is at row `(s - 1) % samples`.
    pub fn heard(&self) -> &wgpu::Buffer {
        self.lattice.heard()
    }

    /// Measure how much energy goes through some gates in each unit of time, and keep the last
    /// `samples` steps. See [`Maxwell::flows`].
    pub fn set_meters(&mut self, gpu: &GpuContext, gates: &[Gate<D>], samples: u32) {
        let area = libm::powf(self.map.spacing(), D::AXES as f32 - 1.0);
        let scale = area * self.settings.light;
        let meters: Vec<Meter> = gates
            .iter()
            .map(|gate| gate.meter(&self.map, scale))
            .collect();
        self.lattice.set_meters(gpu, &meters, samples);
    }

    /// What the meters say (Poynting's vector, added up over each gate), in rows as in
    /// [`Maxwell::heard`].
    pub fn flows(&self) -> &wgpu::Buffer {
        self.lattice.flows()
    }

    /// Measure how light pushes what is in some boxes, and keep the last `samples` steps. See
    /// [`Maxwell::forces`].
    pub fn set_cages(&mut self, gpu: &GpuContext, cages: &[Cage<D>], samples: u32) {
        let raw: Vec<RawCage> = cages
            .iter()
            .map(|cage| cage.raw(&self.map, self.permittivity_at(cage.lower) as f32))
            .collect();
        self.lattice.set_cages(gpu, &raw, samples);
    }

    /// The force along each axis, in 2D on each unit of length, and then the torque around the third axis
    /// through the middle of the box, which has to be multiplied by the width of a cell: four `f32` for
    /// each box, in rows as in [`Maxwell::heard`].
    ///
    /// Only the mean over whole turns of the light is a force on the thing. What is on top of that
    /// goes in and out of the light around it.
    pub fn forces(&self) -> &wgpu::Buffer {
        self.lattice.forces()
    }

    /// Keep the mean square of the electric field in every cell, over about this much time. Until
    /// that has passed it is the mean since now. Without a time, stop.
    pub fn set_average(&mut self, gpu: &GpuContext, time: Option<f32>) {
        let steps = time.map(|time| (time / self.settings.time_step).max(1.0));
        self.lattice.set_average(gpu, steps);
    }

    /// The mean square of the electric field: one `f32` for each cell.
    pub fn average(&self) -> &wgpu::Buffer {
        self.lattice.average()
    }

    /// Pick some colours out of the electric field in every cell, over about this much time: how strong
    /// each frequency is, in turns for each unit of time, and its phase. Frequencies that differ by
    /// less than the inverse of the time are heard together. Without frequencies, stop.
    ///
    /// Fails if the device can't hold it: two `f32` for each cell, each part of the electric field and
    /// each frequency.
    pub fn set_tones(
        &mut self,
        gpu: &GpuContext,
        frequencies: &[f32],
        time: f32,
    ) -> Result<(), FieldError> {
        let step = f64::from(self.settings.time_step);
        let turns: Vec<f64> = frequencies.iter().map(|f| f64::from(*f) * step).collect();
        let steps = (time / self.settings.time_step).max(1.0);
        self.lattice
            .set_tones(gpu, &turns, self.electric_parts(), steps)
    }

    /// The colours: for each frequency, for each part of the electric field, the real parts of all
    /// cells and then the imaginary ones. A field `a cos(2 pi f t - b)` has the real part `a cos(b)` and
    /// the imaginary part `a sin(b)`.
    pub fn tones(&self) -> &wgpu::Buffer {
        self.lattice.tones()
    }

    /// How many parts the electric field has.
    pub fn electric_parts(&self) -> u32 {
        self.settings.parts()[0].iter().flatten().count() as u32
    }

    /// Add to the electric field in a round patch before the next step: across the plane, or
    /// along y if it lies in it, and up in 3D.
    pub fn poke(&mut self, at: D::Vec, radius: f32, strength: f32) {
        let spacing = self.map.spacing();
        let at = wide::<D>(at).map(|x| x as f32 / spacing);
        let electric = self.settings.parts()[0];
        let part = electric[2].or(electric[1]).unwrap_or(0);
        self.lattice.poke(part, at, radius / spacing, strength);
    }

    /// Record `steps` steps.
    pub fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        self.lattice.encode(gpu, encoder, steps);
    }

    /// Time that has passed.
    pub fn time(&self) -> f64 {
        self.lattice.time()
    }

    /// Steps recorded so far.
    pub fn steps(&self) -> u64 {
        self.lattice.steps()
    }

    /// One `f32` for each cell and part of a field, part after part, in the order of
    /// [`Map::cells`].
    ///
    /// In 3D these are the electric field along x, y and z, and then the magnetic one. In 2D, the
    /// field that points out of the plane comes first, and then the other one along x and y. Part
    /// c of the electric field is in the middle of a cell along axis c, and on the lower faces
    /// along the others. Part c of the magnetic field is on the lower face along axis c, and in the
    /// middle along the others, and half a step behind.
    pub fn values(&self) -> &wgpu::Buffer {
        self.lattice.waves()
    }

    /// What matter remembers: one `f32` for each cell and number, number after number. For each
    /// electric pole, and for each part of the electric field in it, first how far its current has got
    /// and then how fast it goes on. For atoms see [`Maxwell::levels_at`].
    pub fn memory(&self) -> &wgpu::Buffer {
        self.lattice.poles()
    }

    /// Where the share of atoms in level 1 starts in [`Maxwell::memory`], if there are any. In 3D,
    /// and with an electric field in the plane, it is that of the atoms along each axis after each
    /// other. Then come those in level 2 and in level 3. Level 1 is counted from how it is at rest.
    pub fn levels_at(&self) -> Option<u32> {
        let traits = self.settings.traits();
        let parts = self.settings.parts();
        let parts = parts.map(|parts| parts.iter().flatten().count() as u32);
        let first = traits.levels_at(parts) * self.map.cells().len() as u32;
        traits.atoms.then_some(first)
    }

    /// Record replacing all [`Maxwell::values`].
    ///
    /// In matter that light changes, and with more than one part of the electric field, these are
    /// what the field would be without that change.
    pub fn encode_values(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        values: &[f32],
    ) -> Result<(), FieldError> {
        self.lattice.encode_values(gpu, encoder, values)
    }

    /// Record adding up the energy, into [`Maxwell::totals`].
    pub fn encode_totals(&self, encoder: &mut wgpu::CommandEncoder) {
        self.lattice.encode_totals(encoder);
    }

    /// Record counting the atoms in each level, into [`Maxwell::atoms`]. There have to be some in
    /// the matter.
    pub fn encode_atoms(&self, encoder: &mut wgpu::CommandEncoder) {
        self.lattice.encode_counts(encoder);
    }

    /// Four `f32`, for [`Maxwell::levels_from`]. The third is the highest share of atoms anywhere by
    /// which there are more in level 2 than in level 1.
    pub fn atoms(&self) -> &wgpu::Buffer {
        self.lattice.counted()
    }

    /// In how much of the volume the atoms are in levels 1, 2 and 3, from what is in
    /// [`Maxwell::atoms`]. Times [`Atoms::energy`](crate::Atoms::energy), it is how much energy
    /// that many can give.
    pub fn levels_from(&self, atoms: [f32; 4]) -> [f64; 3] {
        let cell = libm::pow(f64::from(self.map.spacing()), D::AXES as f64);
        [atoms[0], atoms[1], atoms[3]].map(|sum| f64::from(sum) * cell)
    }

    /// Wait for what [`Maxwell::levels_from`] gives.
    pub fn levels(&self, gpu: &GpuContext) -> Result<[f64; 3], FieldError> {
        Ok(self.levels_from(self.lattice.read_counts(gpu)?))
    }

    /// Record putting this share of all atoms into levels 1, 2 and 3. The rest is in level 0.
    pub fn encode_levels(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        levels: [f32; 3],
    ) {
        let traits = self.settings.traits();
        if !traits.atoms {
            return;
        }
        let parts = self.settings.parts();
        let electric = parts[0].iter().flatten().count();
        let count = self.map.cells().len();
        // Level 1 is counted from how it is at rest, which may be different in each material.
        let rests = |i: usize| match &self.settings.matter[usize::from(self.map.material(i))] {
            Matter::Rich(rich) => rich.atoms.is_some_and(|atoms| atoms.two),
            _ => false,
        };
        let mut values = Vec::with_capacity(3 * electric * count);
        for (level, share) in levels.iter().enumerate() {
            for _ in 0..electric {
                values.extend((0..count).map(|i| {
                    let rest = if level == 0 && rests(i) { 1.0 } else { 0.0 };
                    share - rest
                }));
            }
        }
        let first = traits.levels_at(parts.map(|parts| parts.iter().flatten().count() as u32));
        self.lattice.encode_poles(gpu, encoder, first, &values);
    }

    /// Four `f32`: for [`Maxwell::energy_from`], but the third is the strongest electric field.
    pub fn totals(&self) -> &wgpu::Buffer {
        self.lattice.total()
    }

    /// The energy, from what is in [`Maxwell::totals`]: in the fields, with what they bend in matter,
    /// and in the poles.
    pub fn energy_from(&self, totals: [f32; 4]) -> [f64; 2] {
        let cell = libm::pow(f64::from(self.map.spacing()), D::AXES as f64);
        let [electric, magnetic, _, poles] = totals.map(f64::from);
        [(electric + magnetic) * cell / 2.0, poles * cell / 2.0]
    }

    /// Wait for the energy: that in the fields, and that in the poles.
    pub fn energy(&self, gpu: &GpuContext) -> Result<[f64; 2], FieldError> {
        Ok(self.energy_from(self.lattice.read_totals(gpu)?))
    }
}
