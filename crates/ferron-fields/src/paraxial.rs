//! Light that goes almost straight ahead, such as a laser beam. The way along the beam takes the
//! place of time: a picture of the light across its way changes from place to place.
//!
//! In matter whose index falls where light is bright, the light pushes itself apart like a gas, and
//! the picture moves as a superfluid does: a fluid of light, with sound, vortices, and no drag on
//! things that are slow. If the index grows with the light, a strong beam pulls itself together
//! instead.

use std::f64::consts::TAU;

use bytemuck::{Pod, Zeroable};
use ferron_core::glam::Vec2;
use ferron_gpu::{GpuContext, read_buffer};

use crate::FieldError;
use crate::error::{check, check_not_negative, check_positive};
use crate::fft::{LONGEST, rounded, stages};
use crate::lattice::{Stage, compute_pass, filled, uniform_buffer};

/// The steps that one upload of places is for.
const BEATS: u32 = 64;

/// How many dents there can be.
const DENTS: usize = 64;

/// Everything about a beam but its light.
#[derive(Clone, Debug, PartialEq)]
pub struct ParaxialSettings {
    /// How many cells there are along x and y, across the beam: powers of two up to 2048. With one
    /// along y, the light is a sheet.
    pub size: [u32; 2],
    /// How wide a cell is.
    pub spacing: f32,
    /// The radians of the light for each unit of length ahead, in the matter.
    pub wave: f32,
    /// By what part the index grows where the brightness (the square of the size of the field) is 1.
    /// Below 0, light pushes itself apart.
    pub bend: f32,
    /// How bright light has to be so that the index changes only half as much as it would with
    /// [`ParaxialSettings::bend`] alone. Infinity if there is no end to it.
    pub full: f32,
    /// What part of its energy the matter takes from the light for each unit of length.
    pub loss: f32,
    /// Whether light leaves at the ends of x and y. If not, it comes back in at the other end.
    pub open: [bool; 2],
    /// How wide the strip along open ends is that takes in light.
    pub margin: f32,
    /// If this is above 0, the strip doesn't take in light, but holds it at this brightness: for a
    /// beam that is much wider than the grid. It takes in most of the sound that gets there.
    pub rest: f32,
    /// How far ahead a step goes.
    pub step: f32,
}

impl ParaxialSettings {
    /// Clear matter that light doesn't change, with open ends.
    pub fn new(size: [u32; 2], spacing: f32, wave: f32) -> Self {
        let shortest = size.iter().filter(|&&n| n > 1).min().copied().unwrap_or(1);
        let mut settings = Self {
            size,
            spacing,
            wave,
            bend: 0.0,
            full: f32::INFINITY,
            loss: 0.0,
            open: [true; 2],
            margin: 0.1 * shortest as f32 * spacing,
            rest: 0.0,
            step: 1.0,
        };
        settings.step = settings.usual_step();
        settings
    }

    /// A step in which the shortest waves on the grid turn by two fifths, compared with light straight
    /// ahead. Beyond a half, waves can grow that aren't there in nature if light changes the matter
    /// (Weideman and Herbst 1986).
    pub fn usual_step(&self) -> f32 {
        let axes = self.size.iter().filter(|&&n| n > 1).count().max(1) as f64;
        let steepest = TAU / 2.0 / f64::from(self.spacing);
        (0.4 * TAU * 2.0 * f64::from(self.wave) / (axes * steepest * steepest)) as f32
    }

    /// How fast sound goes in the fluid of light where it is this bright: how far to the side for each
    /// unit of length ahead. It is also the angle in radians up to which light flows around small
    /// things without being held back.
    pub fn sound(&self, bright: f32) -> f32 {
        libm::sqrtf((-self.bend * bright).max(0.0))
    }

    /// How far the fluid of light needs to get back to its brightness next to something that is dark,
    /// such as a vortex.
    pub fn healing(&self, bright: f32) -> f32 {
        1.0 / (self.wave * self.sound(bright))
    }

    fn check(&self) -> Result<(), FieldError> {
        check_positive("the width of a cell", self.spacing)?;
        check_positive("the radians for each length", self.wave)?;
        check("the bend", self.bend, self.bend.is_finite(), "a number")?;
        check("the brightest", self.full, self.full > 0.0, "above 0")?;
        check_not_negative("the loss", self.loss)?;
        check_not_negative("the brightness at the ends", self.rest)?;
        check_positive("a step", self.step)?;
        for (axis, &cells) in self.size.iter().enumerate() {
            let least = 2 - axis as u32;
            if !cells.is_power_of_two() || !(least..=LONGEST).contains(&cells) {
                return Err(FieldError::Size {
                    axis,
                    cells,
                    needs: format!("needs a power of two up to {LONGEST}"),
                });
            }
            let long = cells as f32 * self.spacing;
            let ok = self.margin > 0.0 && self.margin <= 0.5 * long;
            let ok = ok || !self.open[axis] || cells == 1;
            let range = "above 0, and at most half the grid";
            check("the margin", self.margin, ok, range)?;
        }
        Ok(())
    }
}

/// A place where the index is a little different, with soft edges. Light flows around it, or through
/// it, or is held by it. Another beam can make one, or a rod of other glass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dent {
    /// Where its middle is. A sheet of light is at y = 0.
    pub at: Vec2,
    /// From its middle to one end, for something long like a wall. Zero if it is round.
    pub along: Vec2,
    /// How much further to the side it gets for each unit of length ahead.
    pub slope: Vec2,
    /// How far from its middle the index has changed only a third as much (as `exp(-1)`).
    pub width: f32,
    /// By what part the index changes in the middle. Light keeps out where it is below 0.
    pub depth: f32,
}

/// `Beam` in `paraxial.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Uniform {
    size: [u32; 2],
    spacing: f32,
    wave: f32,
    bend: f32,
    full: f32,
    left: f32,
    dents: u32,
    margin: [f32; 2],
    edge: f32,
    rest: f32,
}

const _: () = assert!(size_of::<Uniform>() == 48);

/// `Dent` in `paraxial.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct RawDent {
    at: [f32; 2],
    along: [f32; 2],
    slope: [f32; 2],
    width: f32,
    depth: f32,
}

const _: () = assert!(size_of::<RawDent>() == 32);

/// What a picture of the light adds up to.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ParaxialTotals {
    /// The brightness times the area: the power of the beam.
    pub power: f64,
    /// The highest brightness.
    pub brightest: f64,
    /// How the light pushes all dents together, for each unit of length ahead: how much momentum it
    /// gives them, which is the brightness times the area times the angle.
    pub push: Vec2,
    /// Vortices that turn left, and those that turn right. In the dark, there can be many that nobody
    /// would see.
    pub vortices: [u32; 2],
    /// The square of the brightness times the area.
    pub square: f64,
    /// The brightness times how much the dents and [`Paraxial::encode_index`] change the index, times
    /// the area.
    pub held: f64,
}

/// A beam of light, seen across its way.
pub struct Paraxial {
    settings: ParaxialSettings,
    buffers: Buffers,
    there: Vec<Stage>,
    back: Vec<Stage>,
    /// For half a step, which is how each run begins and ends, and for a whole one between two steps.
    pushes: [Stage; 2],
    spread: Stage,
    tick: Stage,
    look: Stage,
    sums: [Stage; 2],
    slicing: Option<Slicing>,
    dents: Vec<Dent>,
    /// Whether the settings or the dents changed since the last step.
    changed: bool,
    steps: u64,
}

/// What keeps the whole beam.
struct Slicing {
    every: u32,
    /// Take one, and count it.
    stages: [Stage; 2],
}

struct Buffers {
    uniform: wgpu::Buffer,
    field: wgpu::Buffer,
    dents: wgpu::Buffer,
    ground: wgpu::Buffer,
    places: wgpu::Buffer,
    clock: wgpu::Buffer,
    views: wgpu::Buffer,
    totals: wgpu::Buffer,
    slices: wgpu::Buffer,
}

impl Paraxial {
    /// The limits a device needs for a grid of `size` cells along x and y.
    pub fn required_limits(size: [u32; 2]) -> wgpu::Limits {
        let field = u64::from(size[0]) * u64::from(size[1]) * 8;
        let base = wgpu::Limits::default();
        wgpu::Limits {
            max_buffer_size: base.max_buffer_size.max(field),
            max_storage_buffer_binding_size: base.max_storage_buffer_binding_size.max(field),
            ..base
        }
    }

    /// Set up matter without light.
    ///
    /// Fails if the settings make no sense, or the device doesn't meet
    /// [`Paraxial::required_limits`].
    pub fn new(gpu: &GpuContext, settings: ParaxialSettings) -> Result<Self, FieldError> {
        settings.check()?;
        gpu.require_limits(&Self::required_limits(settings.size))?;
        let size = settings.size;
        let count = size[0] * size[1];
        let buffers = Buffers {
            uniform: uniform_buffer(gpu, "beam", bytemuck::bytes_of(&raw(&settings, 0))),
            field: gpu.storage_buffer("field", count * 2),
            dents: gpu.storage_buffer("dents", (DENTS * size_of::<RawDent>() / 4) as u32),
            ground: gpu.storage_buffer("ground", count),
            places: gpu.storage_buffer("places", BEATS + 1),
            clock: gpu.storage_buffer("clock", 2),
            views: gpu.storage_buffer("views", count * 2),
            totals: gpu.storage_buffer("totals", 8),
            slices: gpu.storage_buffer("slices", 1),
        };
        let rows = gpu.storage_buffer("rows", size[1] * 8);
        let Buffers {
            uniform,
            field,
            dents,
            ground,
            places,
            clock,
            views,
            totals,
            ..
        } = &buffers;
        let shader = format!(
            "const SKIP: u32 = 1u;\n{}",
            include_str!("shaders/paraxial.wgsl")
        );
        let all = [size[0].div_ceil(64), size[1], 1];
        let [there, back] = stages(gpu, field, size);
        let stage = |entry: &str, own: &[(u32, &wgpu::Buffer)], groups| {
            Stage::new(gpu, &shader, entry, own, groups)
        };
        let base = [(0, uniform), (1, field)];
        let turns = filled(gpu, "turns", bytemuck::cast_slice(&turns(&settings)));
        let pushes = [[0.5, 1.0], [1.0, 0.0]].map(|[part, half]| {
            let ahead = [part * settings.step, half, 0.0, 0.0];
            let ahead = uniform_buffer(gpu, "ahead", bytemuck::bytes_of(&ahead));
            let own = [
                (2, &ahead),
                (4, dents),
                (5, places),
                (6, clock),
                (11, ground),
            ];
            stage("push", &[&base[..], &own].concat(), all)
        });
        let sums = [
            stage(
                "add_rows",
                &[&base[..], &[(4, dents), (8, &rows), (11, ground)]].concat(),
                [size[1].div_ceil(64), 1, 1],
            ),
            stage("add_all", &[(0, uniform), (8, &rows), (9, totals)], [1; 3]),
        ];
        Ok(Self {
            there,
            back,
            pushes,
            spread: stage("spread", &[&base[..], &[(3, &turns)]].concat(), all),
            tick: stage("tick", &[(6, clock)], [1; 3]),
            look: stage("look", &[&base[..], &[(7, views)]].concat(), all),
            sums,
            slicing: None,
            dents: vec![],
            changed: false,
            settings,
            buffers,
            steps: 0,
        })
    }

    /// The settings in use.
    pub fn settings(&self) -> &ParaxialSettings {
        &self.settings
    }

    /// Other settings from the next step on. The grid and the step have to stay as they
    /// are, and so does the color of the light.
    pub fn set_settings(&mut self, settings: ParaxialSettings) -> Result<(), FieldError> {
        let same = |a: f32, b: f32| a.to_bits() == b.to_bits();
        let own = &self.settings;
        if settings.size != own.size
            || !same(settings.spacing, own.spacing)
            || !same(settings.wave, own.wave)
            || !same(settings.step, own.step)
        {
            return Err(FieldError::OtherSize);
        }
        settings.check()?;
        self.settings = settings;
        self.changed = true;
        Ok(())
    }

    /// Replace all dents. They go on by themselves with their slope. Up to 64 count.
    pub fn set_dents(&mut self, dents: &[Dent]) {
        self.dents = dents.iter().copied().take(DENTS).collect();
        self.changed = true;
    }

    /// All dents, where they are now.
    pub fn dents(&self) -> &[Dent] {
        &self.dents
    }

    /// Keep the brightness of every so many steps, for a picture of the whole beam: up to `many`
    /// slices, and then the first ones are replaced. `skip` cells along each axis become one. See
    /// [`Paraxial::slices`].
    pub fn set_slices(&mut self, gpu: &GpuContext, every: u32, many: u32, skip: u32) {
        let skip = skip.max(1);
        let size = self.settings.size.map(|cells| cells.div_ceil(skip));
        self.buffers.slices = gpu.storage_buffer("slices", size[0] * size[1] * many.max(1));
        let shader = format!(
            "const SKIP: u32 = {skip}u;\n{}",
            include_str!("shaders/paraxial.wgsl")
        );
        let Buffers {
            uniform,
            field,
            clock,
            slices,
            ..
        } = &self.buffers;
        self.slicing = Some(Slicing {
            every: every.max(1),
            stages: [
                Stage::new(
                    gpu,
                    &shader,
                    "slice",
                    &[(0, uniform), (1, field), (6, clock), (10, slices)],
                    [size[0].div_ceil(64), size[1], 1],
                ),
                Stage::new(gpu, &shader, "next_slice", &[(6, clock)], [1; 3]),
            ],
        });
        self.steps = 0;
    }

    /// The slices that [`Paraxial::set_slices`] keeps, one `f32` for each cell: those next to each
    /// other along x first, then along y, and then ahead. Slice number `s`, counted from 0 for light as
    /// it comes in, is at `s % many`.
    pub fn slices(&self) -> &wgpu::Buffer {
        &self.buffers.slices
    }

    /// Record starting again from where the light comes in, for [`Paraxial::steps`] and the slices.
    pub fn encode_start(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.steps = 0;
        encoder.clear_buffer(&self.buffers.clock, 0, None);
    }

    /// Record `steps` steps: half a push, spread, half a push (Strang 1968).
    pub fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        let step = f64::from(self.settings.step);
        let mut left = steps;
        while left > 0 {
            let some = left.min(BEATS);
            left -= some;
            self.encode_dents(gpu, encoder);
            let places: Vec<f32> = (0..=some).map(|n| (f64::from(n) * step) as f32).collect();
            gpu.record_write(encoder, &self.buffers.places, &places);
            encoder.clear_buffer(&self.buffers.clock, 0, Some(4));
            let mut pass = compute_pass(encoder, "beam");
            if let Some(slicing) = &self.slicing
                && self.steps == 0
            {
                slicing
                    .stages
                    .iter()
                    .for_each(|stage| stage.encode(&mut pass));
            }
            let [half, whole] = &self.pushes;
            half.encode(&mut pass);
            self.tick.encode(&mut pass);
            for number in 1..=some {
                self.steps += 1;
                self.there.iter().for_each(|stage| stage.encode(&mut pass));
                self.spread.encode(&mut pass);
                self.back.iter().for_each(|stage| stage.encode(&mut pass));
                let slicing = self.slicing.as_ref();
                let slicing = slicing.filter(|all| self.steps.is_multiple_of(all.every.into()));
                // The end of this step and the start of the next one are one push, unless somebody
                // looks at the light between them.
                if let Some(slicing) = slicing {
                    half.encode(&mut pass);
                    slicing
                        .stages
                        .iter()
                        .for_each(|stage| stage.encode(&mut pass));
                }
                match (number == some, slicing.is_some()) {
                    (false, false) => whole.encode(&mut pass),
                    (true, true) => {}
                    _ => half.encode(&mut pass),
                }
                self.tick.encode(&mut pass);
            }
            drop(pass);
            for dent in &mut self.dents {
                dent.at += (f64::from(some) * step) as f32 * dent.slope;
            }
            self.changed |= self.dents.iter().any(|dent| dent.slope != Vec2::ZERO);
        }
        self.look.encode(&mut compute_pass(encoder, "look"));
    }

    fn encode_dents(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        if !std::mem::take(&mut self.changed) {
            return;
        }
        let raw_dents: Vec<RawDent> = self
            .dents
            .iter()
            .map(|dent| RawDent {
                at: dent.at.to_array(),
                along: dent.along.to_array(),
                slope: dent.slope.to_array(),
                width: dent.width.max(1e-6),
                depth: dent.depth,
            })
            .collect();
        let uniform = raw(&self.settings, raw_dents.len() as u32);
        gpu.record_write(encoder, &self.buffers.uniform, &[uniform]);
        if !raw_dents.is_empty() {
            gpu.record_write(encoder, &self.buffers.dents, &raw_dents);
        }
    }

    /// How far ahead the light has got.
    pub fn ahead(&self) -> f64 {
        self.steps as f64 * f64::from(self.settings.step)
    }

    /// Steps since the start.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The light: two `f32` for each cell, the real and the imaginary part, with neighbours along x
    /// next to each other. The turns of light straight ahead are left out.
    pub fn values(&self) -> &wgpu::Buffer {
        &self.buffers.field
    }

    /// How bright it is, one `f32` for each cell, and after all of them the phase, from -pi to pi.
    pub fn views(&self) -> &wgpu::Buffer {
        &self.buffers.views
    }

    /// Record replacing all [`Paraxial::values`].
    pub fn encode_values(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        values: &[[f32; 2]],
    ) -> Result<(), FieldError> {
        if values.len() as u64 * 8 != self.buffers.field.size() {
            return Err(FieldError::OtherSize);
        }
        gpu.record_write(encoder, &self.buffers.field, values);
        self.look.encode(&mut compute_pass(encoder, "look"));
        Ok(())
    }

    /// Record replacing by what part the index is different in each cell, besides the dents: a lens, a
    /// lattice, or rough glass. It stays the same on the way ahead until this is called again, and it is
    /// 0 at first.
    pub fn encode_index(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        index: &[f32],
    ) -> Result<(), FieldError> {
        if index.len() as u64 * 4 != self.buffers.ground.size() {
            return Err(FieldError::OtherSize);
        }
        gpu.record_write(encoder, &self.buffers.ground, index);
        Ok(())
    }

    /// Record adding up the light, into [`Paraxial::totals`].
    pub fn encode_totals(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.encode_dents(gpu, encoder);
        let mut pass = compute_pass(encoder, "totals");
        self.sums.iter().for_each(|stage| stage.encode(&mut pass));
    }

    /// Eight `f32`, for [`Paraxial::totals_from`].
    pub fn totals(&self) -> &wgpu::Buffer {
        &self.buffers.totals
    }

    /// What is in [`Paraxial::totals`].
    pub fn totals_from(&self, totals: [f32; 8]) -> ParaxialTotals {
        let ParaxialSettings { size, spacing, .. } = self.settings;
        let across = if size[1] == 1 { 1.0 } else { 2.0 };
        let cell = libm::pow(f64::from(spacing), across);
        let [bright, brightest, x, y, left, right, square, held] = totals;
        ParaxialTotals {
            power: f64::from(bright) * cell,
            brightest: f64::from(brightest),
            push: Vec2::new(x, y) * cell as f32,
            vortices: [left, right].map(|many| many as u32),
            square: f64::from(square) * cell,
            held: f64::from(held) * cell,
        }
    }

    /// Add up the light, and wait for the result.
    pub fn read_totals(&mut self, gpu: &GpuContext) -> Result<ParaxialTotals, FieldError> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.encode_totals(gpu, &mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
        let totals: Vec<f32> = read_buffer(gpu, self.totals(), 8)?;
        Ok(self.totals_from(std::array::from_fn(|i| totals[i])))
    }
}

/// What each wave turns by in a step, for those along x and then for those along y.
fn turns(settings: &ParaxialSettings) -> Vec<[f32; 2]> {
    let each = settings.size.iter().flat_map(|&cells| {
        let longest = TAU / (f64::from(cells) * f64::from(settings.spacing));
        (0..cells).map(move |n| {
            // The second half are waves to the other side.
            let n = if 2 * n > cells { cells - n } else { n };
            let wave = if cells > 1 {
                f64::from(n) * longest
            } else {
                0.0
            };
            let ahead = f64::from(settings.step) / (2.0 * f64::from(settings.wave));
            let (sin, cos) = libm::sincos(wave * wave * ahead);
            rounded([cos, -sin])
        })
    });
    each.collect()
}

fn raw(settings: &ParaxialSettings, dents: u32) -> Uniform {
    let margin = settings.margin / settings.spacing;
    Uniform {
        size: settings.size,
        spacing: settings.spacing,
        wave: settings.wave,
        bend: settings.bend,
        full: settings.full.min(f32::MAX),
        // The field is the root of the energy. The GPU's own exponential would be a little wrong in
        // every step.
        left: libm::exp(-0.25 * f64::from(settings.loss) * f64::from(settings.step)) as f32,
        dents,
        margin: [0, 1].map(|i| {
            if settings.open[i] && settings.size[i] > 1 {
                margin
            } else {
                0.0
            }
        }),
        // Enough for sound, and for waves as long as the margin.
        edge: {
            let margin = settings.margin.max(settings.spacing);
            let free = TAU as f32 / (settings.wave * margin);
            12.0 * free.max(settings.sound(settings.rest)) / margin
        },
        rest: settings.rest,
    }
}
