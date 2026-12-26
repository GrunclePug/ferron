//! Sound in air, water and between walls.

use ferron_core::Dim;
use ferron_gpu::GpuContext;

use crate::error::{check, check_positive};
use crate::gauge::{Gate, Meter};
use crate::lattice::{Kind, Lattice, Rules, check_edges, layers};
use crate::source::{Beam, Ground, unit, wide};
use crate::{Edge, FieldError, Layer, Map, Signal, Stencil, Weights};

/// What a cell is filled with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Medium {
    /// Something that sound goes through, such as air or water.
    Fluid {
        /// Mass by volume.
        density: f32,
        /// How fast sound goes.
        speed: f32,
    },
    /// Something so hard and heavy that it doesn't move.
    Wall {
        /// What part of the sound that falls straight on it stays in it, from 0 for concrete to 1
        /// for an opening.
        absorption: f32,
    },
}

/// Something that makes sound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SoundSource<D: Dim> {
    /// Something small that pushes air out and pulls it back in, the same in all directions.
    Speaker {
        /// Its middle.
        at: D::Vec,
        /// How large it is. One that is smaller than a cell is a point in the middle of its cell.
        radius: f32,
        /// How much volume goes in and out for each unit of time at most. In 2D that is for each
        /// unit of depth.
        flow: f32,
        /// What it does over time.
        signal: Signal,
    },
    /// A wave that goes one way. Its amplitude is a pressure.
    Beam(Beam<D>),
}

/// Everything about the sound but the map.
#[derive(Clone, Debug, PartialEq)]
pub struct SoundSettings<D: Dim> {
    /// What the numbers in the map stand for.
    pub media: Vec<Medium>,
    /// What is at the ends of each axis.
    pub edges: D::PerAxis<[Edge; 2]>,
    /// The absorption of those that are walls.
    pub absorption: D::PerAxis<[f32; 2]>,
    /// How open edges work.
    pub layer: Layer,
    /// How slopes are taken.
    pub stencil: Stencil,
    /// How much time a step takes.
    pub time_step: f32,
}

impl<D: Dim> SoundSettings<D> {
    /// Air at 20 °C in SI units, with open edges, and steps that suit cells of this `spacing`.
    pub fn air(spacing: f32) -> Self {
        let mut settings = Self {
            media: vec![
                Medium::Fluid {
                    density: 1.204,
                    speed: 343.2,
                },
                Medium::Wall { absorption: 0.0 },
            ],
            edges: D::per_axis(|_| [Edge::Open; 2]),
            absorption: D::per_axis(|_| [0.0; 2]),
            layer: Layer::default(),
            stencil: Stencil::default(),
            time_step: 0.0,
        };
        settings.time_step = 0.8 * settings.longest_time_step(spacing);
        settings
    }

    /// The speeds of sound in the fluids.
    fn speeds(&self) -> impl Iterator<Item = f64> + '_ {
        self.media.iter().filter_map(|medium| match medium {
            Medium::Fluid { speed, .. } => Some(f64::from(*speed)),
            Medium::Wall { .. } => None,
        })
    }

    /// The longest time step that works for cells of this `spacing`. Shorter ones are more exact.
    pub fn longest_time_step(&self, spacing: f32) -> f32 {
        let fastest = self.speeds().fold(0.0, f64::max);
        let longest = Weights::longest_step(self.stencil, D::AXES);
        // Where materials meet, rounding must not push it over the limit.
        (longest * f64::from(spacing) / fastest * 0.9999) as f32
    }

    /// The weights of the slopes, which also say how exact the speed of a wave is.
    pub fn weights(&self, spacing: f32) -> Weights {
        let step = f64::from(self.time_step) / f64::from(spacing);
        let courants: Vec<f64> = self.speeds().map(|speed| speed * step).collect();
        Weights::fitted(self.stencil, &courants, D::AXES)
    }

    fn check(&self, map: &Map<D>) -> Result<(), FieldError> {
        let part =
            |name, value: f32| check(name, value, (0.0..=1.0).contains(&value), "from 0 to 1");
        for medium in &self.media {
            match *medium {
                Medium::Fluid { density, speed } => {
                    check_positive("the density of a fluid", density)?;
                    check_positive("the speed of sound", speed)?;
                }
                Medium::Wall { absorption } => part("the absorption of a wall", absorption)?,
            }
        }
        for axis in 0..D::AXES {
            for absorption in self.absorption[axis] {
                part("the absorption of an edge", absorption)?;
            }
        }
        self.stencil.check()?;
        check_positive("the time step", self.time_step)?;
        let count = self.media.len();
        let ok = (1..=256).contains(&count) && self.speeds().next().is_some();
        check(
            "the number of media",
            count as u32,
            ok,
            "from 1 to 256, with a fluid",
        )?;
        check_materials(map, count)?;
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
        let step = f64::from(self.time_step) / f64::from(map.spacing());
        let mut solid = [0; 8];
        let materials = self
            .media
            .iter()
            .enumerate()
            .map(|(i, medium)| match *medium {
                Medium::Fluid { density, speed } => {
                    let [density, speed] = [density, speed].map(f64::from);
                    let stiffness = density * speed * speed;
                    [(step / density) as f32, (step * stiffness) as f32, 0.0, 0.0]
                }
                Medium::Wall { absorption } => {
                    solid[i / 32] |= 1 << (i % 32);
                    [0.0, 0.0, ease(absorption), 0.0]
                }
            })
            .collect();
        let side = |end: usize| {
            std::array::from_fn(|axis| {
                if axis < D::AXES {
                    ease(self.absorption[axis][end])
                } else {
                    0.0
                }
            })
        };
        let fastest = self.speeds().fold(0.0, f64::max) * step;
        Rules {
            materials,
            solid,
            weights: self.weights(map.spacing()),
            sides: [side(0), side(1)],
            layers: layers(self.layer, fastest, f64::from(self.time_step)),
            changes: vec![],
        }
    }
}

/// How easily a wall gives way, compared with the air in front of it, if it takes in this part of
/// the sound.
fn ease(absorption: f32) -> f32 {
    let back = libm::sqrtf(1.0 - absorption);
    (1.0 - back) / (1.0 + back)
}

/// Whether all numbers in the map are in the list.
pub(crate) fn check_materials<D: Dim>(map: &Map<D>, materials: usize) -> Result<(), FieldError> {
    let highest = map
        .cells()
        .iter()
        .map(|cell| (cell & 0xff).max(cell >> 8 & 0xff) as u8)
        .max()
        .unwrap_or(0);
    if usize::from(highest) < materials {
        return Ok(());
    }
    let found = highest;
    Err(FieldError::Material { found, materials })
}

fn kind<D: Dim>() -> Kind {
    let around = |axis: usize| {
        if axis < D::AXES {
            format!("vec2({axis}u, 3u)")
        } else {
            "vec2(3u, 3u)".to_owned()
        }
    };
    let names = format!(
        "const AROUND = array<vec2<u32>, 3>({}, {}, {});\n\
         const WALLED = array<u32, 3>(1u, 2u, 3u);\n\
         const STOPS = array<u32, 3>(1u, 2u, 4u);\n",
        around(0),
        around(1),
        around(2)
    );
    Kind {
        shader: include_str!("shaders/sound.wgsl"),
        steps: String::new(),
        names,
        halves: [
            vec![("push", &[0, 1, 2, 3, 4, 5, 6])],
            vec![("pull", &[0, 1, 2, 3, 4, 5, 6])],
        ],
        measures: vec![("", &[0, 1, 2, 3, 6])],
        parts: D::AXES as u32 + 1,
        poles: 0,
        slots: 2,
        storage: 8,
    }
}

/// Sound on a grid.
pub struct Sound<D: Dim> {
    settings: SoundSettings<D>,
    map: Map<D>,
    lattice: Lattice,
}

impl<D: Dim> Sound<D> {
    /// The limits a device needs for a grid of `size` cells.
    pub fn required_limits(size: D::PerAxis<u32>) -> wgpu::Limits {
        crate::lattice::required_limits::<D>(size, &kind::<D>())
    }

    /// Set up a silent place.
    ///
    /// Fails if the settings make no sense for the map, or the device doesn't meet
    /// [`Sound::required_limits`].
    pub fn new(
        gpu: &GpuContext,
        settings: SoundSettings<D>,
        map: Map<D>,
    ) -> Result<Self, FieldError> {
        settings.check(&map)?;
        let lattice = Lattice::new(
            gpu,
            &map,
            &kind::<D>(),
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
    pub fn settings(&self) -> &SoundSettings<D> {
        &self.settings
    }

    /// What is where.
    pub fn map(&self) -> &Map<D> {
        &self.map
    }

    /// Put other things on the grid, from the next step on. The sound goes on around them.
    pub fn set_map(&mut self, map: Map<D>) -> Result<(), FieldError> {
        check_materials(&map, self.settings.media.len())?;
        if map.size() != self.map.size() || map.spacing() != self.map.spacing() {
            return Err(FieldError::OtherSize);
        }
        self.lattice.set_cells(map.cells())?;
        self.map = map;
        Ok(())
    }

    /// Change what the media are, from the next step on. There have to be as many as before.
    pub fn set_media(&mut self, media: Vec<Medium>) -> Result<(), FieldError> {
        if media.len() != self.settings.media.len() {
            return Err(FieldError::OtherSize);
        }
        let settings = SoundSettings {
            media,
            ..self.settings.clone()
        };
        settings.check(&self.map)?;
        self.lattice.set_rules(settings.rules(&self.map));
        self.settings = settings;
        Ok(())
    }

    /// Replace everything that makes sound.
    pub fn set_sources(&mut self, gpu: &GpuContext, sources: &[SoundSource<D>]) {
        let ground = Ground::new(&self.map);
        let time_step = f64::from(self.settings.time_step);
        let mut signals = vec![];
        // What adds to the velocity, and what adds to the pressure.
        let [mut pushes, mut pulls] = [vec![], vec![]];
        for source in sources {
            let number = signals.len() as u32;
            let (SoundSource::Speaker { at, signal, .. }
            | SoundSource::Beam(Beam { at, signal, .. })) = source;
            let (density, speed) = self.fluid_at(*at);
            signals.push(*signal);
            match source {
                SoundSource::Speaker {
                    at, radius, flow, ..
                } => {
                    let most = f64::from(*flow) * density * speed * speed * time_step;
                    ground.ball::<D>(*at, *radius, [0.5; 3], 0, most, number, &mut pulls);
                }
                SoundSource::Beam(beam) => {
                    let most = f64::from(beam.amplitude) * time_step;
                    let to = unit(wide::<D>(beam.towards));
                    let out = &mut pulls;
                    ground.beam(beam, [0.5; 3], 0, most * speed, speed, number, out);
                    for (axis, part) in to.iter().enumerate().take(D::AXES) {
                        let mut seat = [0.5; 3];
                        seat[axis] = 0.0;
                        let first = self.lattice.first(1 + axis as u32);
                        let most = most * part / density;
                        ground.beam(beam, seat, first, most, speed, number, &mut pushes);
                    }
                }
            }
        }
        self.lattice.set_sources(gpu, signals, [pushes, pulls]);
    }

    /// The density and the speed of sound where `at` is, or those of the first fluid.
    fn fluid_at(&self, at: D::Vec) -> (f64, f64) {
        let here = self.map.cell_at(at);
        let here = here.map(|cell| self.map.material(self.map.index(cell)));
        let fluid = |medium: &Medium| match medium {
            Medium::Fluid { density, speed } => Some((f64::from(*density), f64::from(*speed))),
            Medium::Wall { .. } => None,
        };
        let media = &self.settings.media;
        here.and_then(|i| fluid(&media[usize::from(i)]))
            .or_else(|| media.iter().find_map(fluid))
            .expect("the settings were checked to have a fluid")
    }

    /// Write down the pressure in the cells at some places after every step, and keep the last
    /// `samples` of them. See [`Sound::heard`].
    pub fn set_microphones(&mut self, gpu: &GpuContext, places: &[D::Vec], samples: u32) {
        let ears: Vec<u32> = places
            .iter()
            .map(|place| self.map.nearest(*place))
            .collect();
        self.lattice.set_ears(gpu, &ears, samples);
    }

    /// What the microphones heard: for each kept step, one `f32` for each of them. Step number
    /// `s`, counted from 1, is at row `(s - 1) % samples`.
    pub fn heard(&self) -> &wgpu::Buffer {
        self.lattice.heard()
    }

    /// Measure how much energy goes through some gates in each unit of time, and keep the last
    /// `samples` steps. See [`Sound::flows`].
    pub fn set_meters(&mut self, gpu: &GpuContext, gates: &[Gate<D>], samples: u32) {
        let area = libm::powf(self.map.spacing(), D::AXES as f32 - 1.0);
        let meters: Vec<Meter> = gates
            .iter()
            .map(|gate| gate.meter(&self.map, area))
            .collect();
        self.lattice.set_meters(gpu, &meters, samples);
    }

    /// What the meters say, in rows as in [`Sound::heard`].
    pub fn flows(&self) -> &wgpu::Buffer {
        self.lattice.flows()
    }

    /// Keep the mean square of the pressure in every cell, over about this much time. Until that
    /// has passed it is the mean since now. Without a time, stop.
    pub fn set_average(&mut self, gpu: &GpuContext, time: Option<f32>) {
        let steps = time.map(|time| (time / self.settings.time_step).max(1.0));
        self.lattice.set_average(gpu, steps);
    }

    /// The mean square of the pressure: one `f32` for each cell.
    pub fn average(&self) -> &wgpu::Buffer {
        self.lattice.average()
    }

    /// Push the air in a round patch, by `pressure` in its middle, before the next step.
    pub fn poke(&mut self, at: D::Vec, radius: f32, pressure: f32) {
        let spacing = self.map.spacing();
        let at = wide::<D>(at).map(|x| x as f32 / spacing);
        self.lattice.poke(0, at, radius / spacing, pressure);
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

    /// One `f32` for each cell, in the order of [`Map::cells`]: the pressure in its middle. After
    /// all of these come the velocities along x, on the lower faces of the cells across x, and
    /// then those along the other axes. They are half a step behind.
    pub fn values(&self) -> &wgpu::Buffer {
        self.lattice.waves()
    }

    /// Record replacing all [`Sound::values`].
    pub fn encode_values(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        values: &[f32],
    ) -> Result<(), FieldError> {
        self.lattice.encode_values(gpu, encoder, values)
    }

    /// Record adding up the energy, into [`Sound::totals`].
    pub fn encode_totals(&self, encoder: &mut wgpu::CommandEncoder) {
        self.lattice.encode_totals(encoder);
    }

    /// Four `f32`, for [`Sound::energy_from`].
    pub fn totals(&self) -> &wgpu::Buffer {
        self.lattice.total()
    }

    /// The energy, from what is in [`Sound::totals`]. Walls that don't absorb keep it.
    pub fn energy_from(&self, totals: [f32; 4]) -> f64 {
        let spacing = f64::from(self.map.spacing());
        let unit = libm::pow(spacing, D::AXES as f64 - 1.0) * f64::from(self.settings.time_step);
        (f64::from(totals[0]) + f64::from(totals[1])) * unit / 2.0
    }

    /// Wait for the energy.
    pub fn energy(&self, gpu: &GpuContext) -> Result<f64, FieldError> {
        Ok(self.energy_from(self.lattice.read_totals(gpu)?))
    }
}
