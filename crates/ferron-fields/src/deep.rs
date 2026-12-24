//! Water waves that are not longer than the water is deep, such as those of wind, ships and
//! raindrops. Long ones go faster than short ones, and the shortest are held by the tension of
//! the surface.
//!
//! The waves have to be low compared with their length. Then each length goes at its own speed,
//! and a step of any length is exact.

use std::f64::consts::TAU;

use bytemuck::{Pod, Zeroable};
use ferron_core::glam::Vec2;
use ferron_gpu::GpuContext;

use crate::error::{check, check_not_negative, check_positive};
use crate::fft::{LONGEST, stages};
use crate::lattice::{Stage, compute_pass, filled, uniform_buffer};
use crate::{FieldError, known};

/// The steps that one upload of kicks is for, and how many kicks there can be in it.
const BEATS: usize = 64;
const KICKS: usize = 4096;

/// Everything about deep water.
#[derive(Clone, Debug, PartialEq)]
pub struct DeepSettings {
    /// How many cells there are along x and z: powers of two up to 2048. With one along z it is a
    /// canal, seen from the side.
    pub size: [u32; 2],
    /// How wide a cell is.
    pub spacing: f32,
    /// How fast things fall.
    pub gravity: f32,
    /// How deep the water is, everywhere the same. Infinity will do for the sea.
    pub depth: f32,
    /// The tension of the surface by the density of the water. It matters for waves of a few
    /// centimetres and less.
    pub tension: f32,
    /// Whether waves leave at the ends of x and z. If not, they come back in at the other end.
    pub open: [bool; 2],
    /// How wide the strip along open ends is that takes in waves.
    pub margin: f32,
    /// How fast the water flows, with all that is on it. This way a ship can stay in the middle.
    pub current: Vec2,
    /// How much time a step takes.
    pub time_step: f32,
}

impl DeepSettings {
    /// The tension of clean water by its density, in SI units.
    pub const WATER_TENSION: f32 = 7.28e-5;

    /// A deep sea in SI units with open ends, and 60 steps in a second.
    pub fn new(size: [u32; 2], spacing: f32) -> Self {
        let shortest = size.iter().filter(|&&n| n > 1).min().copied().unwrap_or(1);
        Self {
            size,
            spacing,
            gravity: 9.81,
            depth: f32::INFINITY,
            tension: Self::WATER_TENSION,
            open: [true; 2],
            margin: 0.12 * shortest as f32 * spacing,
            current: Vec2::ZERO,
            time_step: 1.0 / 60.0,
        }
    }

    /// The longest step: that in which the shortest waves almost turn once.
    pub fn longest_time_step(&self) -> f32 {
        let axes = self.size.iter().filter(|&&n| n > 1).count().max(1);
        let steepest = TAU / 2.0 / f64::from(self.spacing) * libm::sqrt(axes as f64);
        (0.9 * TAU / self.turning(steepest)) as f32
    }

    /// How fast waves with so many radians for each length turn, in radians for each unit of time.
    fn turning(&self, wave: f64) -> f64 {
        known::water_wave(
            f64::from(self.gravity),
            f64::from(self.tension),
            f64::from(self.depth),
            wave,
        )
    }

    fn check(&self) -> Result<(), FieldError> {
        check_positive("the width of a cell", self.spacing)?;
        check_positive("gravity", self.gravity)?;
        check("the depth", self.depth, self.depth > 0.0, "above 0")?;
        check_not_negative("the tension", self.tension)?;
        check_positive("the time step", self.time_step)?;
        let ok = self.current.is_finite();
        check("the current", self.current.x, ok, "a number")?;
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
            check(
                "the margin",
                self.margin,
                ok,
                "above 0, and at most half the grid",
            )?;
        }
        let longest = self.longest_time_step();
        if self.time_step > longest {
            return Err(FieldError::TimeStep {
                time_step: f64::from(self.time_step),
                longest: f64::from(longest),
            });
        }
        Ok(())
    }
}

/// Something that floats, and presses down on the water with its weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hull {
    /// Where its middle is.
    pub at: Vec2,
    /// How fast it goes.
    pub velocity: Vec2,
    /// Which way it points. Any length.
    pub heading: Vec2,
    /// How long it is. It has soft ends.
    pub length: f32,
    /// Half its width.
    pub width: f32,
    /// How much water it pushes aside when it lies still. In a canal, for each unit of width.
    pub volume: f32,
}

/// `Water` in `deep.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Uniform {
    size: [u32; 2],
    longest: [f32; 2],
    first: [f32; 2],
    carried: [f32; 2],
    margin: [f32; 2],
    loss: f32,
    _pad: f32,
}

const _: () = assert!(size_of::<Uniform>() == 48);

/// `Kick` in `deep.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Kick {
    at: [f32; 2],
    along: [f32; 2],
    length: f32,
    width: f32,
    level: f32,
    push: f32,
}

const _: () = assert!(size_of::<Kick>() == 32);

/// Deep water on a grid.
pub struct Deep {
    settings: DeepSettings,
    buffers: Buffers,
    there: Vec<Stage>,
    back: Vec<Stage>,
    advance: Stage,
    tick: Stage,
    fade: Option<Stage>,
    split: Stage,
    hulls: Vec<Hull>,
    drops: Vec<Kick>,
    /// Whether the settings changed since the last step.
    changed: bool,
    /// Whether waves turn at another speed than in the last step.
    turned: bool,
    steps: u64,
    time: f64,
}

struct Buffers {
    uniform: wgpu::Buffer,
    field: wgpu::Buffer,
    shears: wgpu::Buffer,
    kicks: wgpu::Buffer,
    spans: wgpu::Buffer,
    clock: wgpu::Buffer,
    levels: wgpu::Buffer,
}

impl Deep {
    /// The limits a device needs for a grid of `size` cells along x and z.
    pub fn required_limits(size: [u32; 2]) -> wgpu::Limits {
        let field = u64::from(size[0]) * u64::from(size[1]) * 8;
        let base = wgpu::Limits::default();
        wgpu::Limits {
            max_buffer_size: base.max_buffer_size.max(field),
            max_storage_buffer_binding_size: base.max_storage_buffer_binding_size.max(field),
            ..base
        }
    }

    /// Set up still water.
    ///
    /// Fails if the settings make no sense, or the device doesn't meet [`Deep::required_limits`].
    pub fn new(gpu: &GpuContext, settings: DeepSettings) -> Result<Self, FieldError> {
        settings.check()?;
        gpu.require_limits(&Self::required_limits(settings.size))?;
        let size = settings.size;
        let count = size[0] * size[1];
        let uniform = raw(&settings);
        let buffers = Buffers {
            uniform: uniform_buffer(gpu, "water", bytemuck::bytes_of(&uniform)),
            field: gpu.storage_buffer("field", count * 2),
            shears: filled(gpu, "shears", bytemuck::cast_slice(&shears(&settings))),
            kicks: gpu.storage_buffer("kicks", (KICKS * size_of::<Kick>() / 4) as u32),
            spans: gpu.storage_buffer("spans", BEATS as u32 * 2),
            clock: gpu.storage_buffer("clock", 1),
            levels: gpu.storage_buffer("levels", count),
        };
        let Buffers {
            uniform,
            field,
            shears,
            kicks,
            spans,
            clock,
            levels,
        } = &buffers;
        let shader = include_str!("shaders/deep.wgsl");
        let all = [size[0].div_ceil(64), size[1], 1];
        let [there, back] = stages(gpu, field, size);
        let advance = [
            (0, uniform),
            (1, field),
            (2, shears),
            (3, kicks),
            (4, spans),
            (5, clock),
        ];
        let around = [(0, uniform), (1, field)];
        let open = (0..2).any(|axis| settings.open[axis] && size[axis] > 1);
        Ok(Self {
            there,
            back,
            advance: Stage::new(gpu, shader, "advance", &advance, all),
            tick: Stage::new(gpu, shader, "tick", &[(5, clock)], [1; 3]),
            fade: open.then(|| Stage::new(gpu, shader, "fade", &around, all)),
            split: Stage::new(
                gpu,
                shader,
                "split",
                &[(0, uniform), (1, field), (6, levels)],
                all,
            ),
            hulls: vec![],
            drops: vec![],
            changed: false,
            turned: false,
            settings,
            buffers,
            steps: 0,
            time: 0.0,
        })
    }

    /// The settings in use.
    pub fn settings(&self) -> &DeepSettings {
        &self.settings
    }

    /// Other settings from the next step on. The grid and which ends are open have to stay as they
    /// are.
    pub fn set_settings(&mut self, settings: DeepSettings) -> Result<(), FieldError> {
        if settings.size != self.settings.size
            || settings.spacing.to_bits() != self.settings.spacing.to_bits()
            || settings.open != self.settings.open
        {
            return Err(FieldError::OtherSize);
        }
        settings.check()?;
        // A ship that turns only changes the current.
        let current = settings.current;
        self.turned |= DeepSettings {
            current,
            ..self.settings.clone()
        } != settings;
        self.settings = settings;
        self.changed = true;
        Ok(())
    }

    /// Replace everything that floats. It goes on by itself at its speed. Up to 16 count.
    pub fn set_hulls(&mut self, hulls: &[Hull]) {
        self.hulls = hulls.iter().copied().take(16).collect();
    }

    /// Everything that floats, where it is now.
    pub fn hulls(&self) -> &[Hull] {
        &self.hulls
    }

    /// Move the surface in a round patch before the next step, by `height` in its middle: down
    /// for a drop that falls in, if it is below 0. The mean level stays as it is.
    pub fn drop(&mut self, at: Vec2, radius: f32, height: f32) {
        self.drops.push(Kick {
            level: height * self.patch(radius),
            ..self.round(at, radius)
        });
    }

    /// Hit the surface in a round patch before the next step, so that its middle begins to move up
    /// or down at about this speed.
    pub fn hit(&mut self, at: Vec2, radius: f32, speed: f32) {
        self.drops.push(Kick {
            push: speed * radius * self.patch(radius),
            ..self.round(at, radius)
        });
    }

    fn round(&self, at: Vec2, radius: f32) -> Kick {
        Kick {
            at: at.to_array(),
            along: [1.0, 0.0],
            length: 0.0,
            width: radius,
            level: 0.0,
            push: 0.0,
        }
    }

    /// How many cells a round patch covers, by its strength in the middle.
    fn patch(&self, radius: f32) -> f32 {
        let one = libm::sqrtf(TAU as f32 / 2.0) * radius / self.settings.spacing;
        if self.settings.size[1] == 1 {
            one
        } else {
            one * one
        }
    }

    /// Record `steps` steps.
    pub fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        if self.changed {
            self.changed = false;
            gpu.record_write(encoder, &self.buffers.uniform, &[raw(&self.settings)]);
        }
        if self.turned {
            self.turned = false;
            gpu.record_write(encoder, &self.buffers.shears, &shears(&self.settings));
        }
        let step = self.settings.time_step;
        let axes = if self.settings.size[1] == 1 { 1 } else { 2 };
        let cell = libm::powf(self.settings.spacing, axes as f32);
        let mut left = steps as usize;
        while left > 0 {
            let some = left.min(BEATS);
            left -= some;
            // Drops count for the first step. What doesn't fit has to wait.
            let room = KICKS - some * self.hulls.len();
            let mut kicks: Vec<Kick> = self.drops.drain(..room.min(self.drops.len())).collect();
            let mut spans = vec![];
            let mut first = 0;
            for _ in 0..some {
                for hull in &mut self.hulls {
                    // Its weight counts in the middle of the step.
                    let at = hull.at + 0.5 * step * hull.velocity;
                    kicks.push(Kick {
                        at: at.to_array(),
                        along: hull.heading.normalize_or(Vec2::X).to_array(),
                        length: hull.length,
                        width: hull.width,
                        level: 0.0,
                        push: -step * self.settings.gravity * hull.volume / cell,
                    });
                    hull.at += step * hull.velocity;
                }
                spans.push([first, kicks.len() as u32]);
                first = kicks.len() as u32;
            }
            gpu.record_write(encoder, &self.buffers.kicks, &kicks);
            gpu.record_write(encoder, &self.buffers.spans, &spans);
            encoder.clear_buffer(&self.buffers.clock, 0, None);
            let mut pass = compute_pass(encoder, "water");
            for _ in 0..some {
                self.there.iter().for_each(|stage| stage.encode(&mut pass));
                self.advance.encode(&mut pass);
                self.tick.encode(&mut pass);
                self.back.iter().for_each(|stage| stage.encode(&mut pass));
                if let Some(fade) = &self.fade {
                    fade.encode(&mut pass);
                }
            }
            drop(pass);
            self.steps += some as u64;
            self.time += some as f64 * f64::from(step);
        }
        self.split.encode(&mut compute_pass(encoder, "levels"));
    }

    /// Time that has passed.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Steps recorded so far.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// How high the surface is: one `f32` for each cell, with neighbours along x next to each
    /// other.
    pub fn levels(&self) -> &wgpu::Buffer {
        &self.buffers.levels
    }

    /// How high the surface is, and the potential of the flow there, whose slope is how fast the
    /// water moves: two `f32` for each cell.
    pub fn values(&self) -> &wgpu::Buffer {
        &self.buffers.field
    }

    /// Record replacing all [`Deep::values`].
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
        self.split.encode(&mut compute_pass(encoder, "levels"));
        Ok(())
    }
}

fn raw(settings: &DeepSettings) -> Uniform {
    let DeepSettings {
        size,
        spacing,
        time_step,
        ..
    } = *settings;
    // An axis with one cell has no waves along it.
    let axis = |axis: usize, value: f32| if size[axis] > 1 { value } else { 0.0 };
    let margin = settings.margin / spacing;
    Uniform {
        size,
        longest: [0, 1].map(|i| axis(i, TAU as f32 / (size[i] as f32 * spacing))),
        first: [0, 1].map(|i| axis(i, 0.5 * spacing)),
        carried: (settings.current * time_step).to_array(),
        margin: [0, 1].map(|i| {
            if settings.open[i] {
                axis(i, margin)
            } else {
                0.0
            }
        }),
        // About as much as waves of the length of the margin turn.
        loss: time_step * libm::sqrtf(TAU as f32 * settings.gravity / settings.margin),
        _pad: 0.0,
    }
}

/// The shears for half a step, for a quarter of all waves. The others are mirror images.
fn shears(settings: &DeepSettings) -> Vec<[f32; 2]> {
    let half = f64::from(settings.time_step) / 2.0;
    let [wide, high] = settings.size;
    let longest = |cells: u32| TAU / (f64::from(cells) * f64::from(settings.spacing));
    (0..=high / 2)
        .flat_map(|z| (0..=wide / 2).map(move |x| [x, z]))
        .map(|[x, z]| {
            let wave = libm::hypot(f64::from(x) * longest(wide), f64::from(z) * longest(high));
            if wave == 0.0 {
                // The mean level stays, and pushes on nothing.
                return [0.0; 2];
            }
            let turning = settings.turning(wave);
            // How fast the surface moves for a potential of 1, and the other way around.
            let rises = wave * depth_factor(settings, wave);
            let falls = f64::from(settings.gravity) + f64::from(settings.tension) * wave * wave;
            let angle = turning * half;
            [
                (rises / turning * libm::tan(angle / 2.0)) as f32,
                (falls / turning * libm::sin(angle)) as f32,
            ]
        })
        .collect()
}

/// How much of a wave the ground lets happen.
fn depth_factor(settings: &DeepSettings, wave: f64) -> f64 {
    libm::tanh(wave * f64::from(settings.depth))
}
