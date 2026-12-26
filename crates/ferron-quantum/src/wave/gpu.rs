//! A matter wave on the GPU. One pass goes over the grid for each axis: it takes whole lines into
//! the memory of its work groups, turns them into waves, moves those, and turns them back.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, Lines, read_buffer};
use wgpu::util::DeviceExt as _;

use super::plain::{finish, slopes};
use super::splitting::Op;
use super::{LONGEST, Magnet, Totals, WaveError, WaveSettings};
use crate::fourier::wave_number;

/// How many pulls one upload is for.
const PULLS: usize = 4096;

/// `Settings` in `wave.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct Uniform {
    touch: [f32; 3],
    touch_width: f32,
    along: [f32; 3],
    touch_energy: f32,
    spacing: f32,
    motion: f32,
    magnet: f32,
    _pad: f32,
}

const _: () = assert!(size_of::<Uniform>() == 48);
const _: () = assert!(std::mem::offset_of!(Uniform, along) == 16);

/// A soft bump or hole that follows the pointer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Touch {
    /// Where its middle is.
    pub at: [f64; 3],
    /// How wide it is: one standard deviation.
    pub width: f64,
    /// How high it is. Below 0 it is a hole that the particle falls into.
    pub energy: f64,
}

/// A force that goes back and forth, such as that of light with waves much longer than the grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drive {
    /// Which way it pulls, with a length of 1.
    pub along: [f64; 3],
    /// How hard it pulls at most.
    pub force: f64,
    /// How many radians it turns in each unit of time.
    pub frequency: f64,
}

/// One particle on a grid, on the GPU.
pub struct Wave {
    settings: WaveSettings,
    uniform: Uniform,
    changed: bool,
    drive: Option<Drive>,
    ops: Vec<Op>,
    buffers: Buffers,
    /// The passes of a whole step after the first potential, which is a part of the first one.
    step: Vec<Pass>,
    /// The potential alone, for the end of a row of steps.
    last: Pass,
    /// The first pass of a row of steps, in which the potential isn't doubled yet.
    first: Pass,
    tick: Pass,
    totals: Vec<Pass>,
    steps: u64,
}

struct Buffers {
    uniform: wgpu::Buffer,
    field: wgpu::Buffer,
    world: wgpu::Buffer,
    caught: wgpu::Buffer,
    angles: Vec<wgpu::Buffer>,
    clock: wgpu::Buffer,
    sums: wgpu::Buffer,
}

struct Pass {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    groups: [u32; 3],
    /// Whether it uses a pull, so that the clock has to go on after it.
    kicks: bool,
}

impl Pass {
    fn encode(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        let [x, y, z] = self.groups;
        pass.dispatch_workgroups(x, y, z);
    }
}

/// The lines along an axis.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Along {
    pub axis: usize,
    pub lines: Lines,
    /// How far the next cell, the next line and the next row of lines are.
    apart: [u32; 3],
    /// Work groups for all of them.
    pub groups: [u32; 2],
}

impl Along {
    pub fn new(size: [u32; 3], axis: usize) -> Self {
        let step = [1, size[0], size[0] * size[1]];
        // Lines next to each other are read together, because their cells are.
        let [beside, beyond] = [[1, 2], [0, 2], [0, 1]][axis];
        let lines = Lines::new(size[axis], size[beside]);
        Self {
            axis,
            lines,
            apart: [step[axis], step[beside], step[beyond]],
            groups: [size[beside] / lines.lines, size[beyond]],
        }
    }

    /// What the shaders have to know about the grid and these lines.
    pub fn wgsl(&self, [x, y, z]: [u32; 3]) -> String {
        let [apart, beside, beyond] = self.apart;
        format!(
            "const SIZE: vec3<u32> = vec3({x}u, {y}u, {z}u);\nconst AXIS: u32 = {}u;\n\
             const APART: u32 = {apart}u;\nconst BESIDE: u32 = {beside}u;\n\
             const BEYOND: u32 = {beyond}u;\n",
            self.axis
        )
    }
}

impl Wave {
    /// The limits that a device needs for these settings.
    pub fn required_limits(settings: &WaveSettings) -> wgpu::Limits {
        let cells = settings.cells() as u64;
        // Two numbers for the field, and up to three for the world.
        let most = 4 * cells * planes(settings).max(2);
        let base = wgpu::Limits::default();
        wgpu::Limits {
            max_buffer_size: base.max_buffer_size.max(most),
            max_storage_buffer_binding_size: base.max_storage_buffer_binding_size.max(most),
            ..base
        }
    }

    /// A particle with this amplitude in each cell. The amplitudes are scaled so that it is there
    /// for sure.
    ///
    /// # Errors
    ///
    /// If a setting makes no sense, the lists don't fit to the grid, or the device doesn't meet
    /// [`Wave::required_limits`].
    pub fn new(
        gpu: &GpuContext,
        settings: WaveSettings,
        field: &[[f32; 2]],
        potential: &[f64],
    ) -> Result<Self, WaveError> {
        settings.check()?;
        settings.check_cells(field.len())?;
        settings.check_cells(potential.len())?;
        gpu.require_limits(&Self::required_limits(&settings))?;
        let uniform = Uniform {
            touch_width: 1.0,
            spacing: settings.spacing as f32,
            motion: (0.5 / settings.mass) as f32,
            magnet: 1.0,
            ..Uniform::zeroed()
        };
        let cells = settings.cells() as u32;
        let along: Vec<Along> = (0..3)
            .filter(|axis| settings.size[*axis] > 1 || *axis == 0)
            .map(|axis| Along::new(settings.size, axis))
            .collect();
        let sums = along.iter().map(|along| sums_of(along) * 8).sum::<u32>();
        let buffers = Buffers {
            uniform: gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("settings"),
                    contents: bytemuck::bytes_of(&uniform),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                }),
            field: filled(gpu, "field", &scaled(&settings, field)),
            world: filled(gpu, "world", &world(&settings, potential)),
            caught: gpu.storage_buffer("caught", if has_loss(&settings) { cells } else { 1 }),
            angles: along
                .iter()
                .map(|along| filled(gpu, "angles", &angles(&settings, along.axis)))
                .collect(),
            clock: gpu.storage_buffer("clock", 1 + PULLS as u32),
            sums: gpu.storage_buffer("sums", sums),
        };
        let ops = settings.splitting.ops();
        let mut wave = Self {
            uniform,
            changed: false,
            drive: None,
            step: vec![],
            first: kick_pass(gpu, &settings, &buffers, [1.0, 0.0], false),
            last: kick_pass(gpu, &settings, &buffers, [1.0, 0.0], false),
            tick: tick_pass(gpu, &settings, &buffers),
            totals: total_passes(gpu, &settings, &buffers, &along),
            ops,
            buffers,
            settings,
            steps: 0,
        };
        wave.set_passes(gpu, &along);
        Ok(wave)
    }

    /// Make the passes of a step. They depend on whether something drives the particle.
    fn set_passes(&mut self, gpu: &GpuContext, along: &[Along]) {
        let (settings, buffers) = (&self.settings, &self.buffers);
        let driven = self.drive.is_some();
        let axes: Vec<(usize, f64)> = if settings.magnet.is_off() {
            (0..along.len()).map(|i| (i, 1.0)).collect()
        } else {
            // With a field it matters which axis comes first, so half of them go backwards.
            let last = along.len() - 1;
            let half = (0..last).map(|i| (i, 0.5));
            let back = (0..last).rev().map(|i| (i, 0.5));
            half.chain([(last, 1.0)]).chain(back).collect()
        };
        let mut passes = vec![];
        let mut first = None;
        let mut kick = [0.0; 2];
        for (number, op) in self.ops.iter().enumerate() {
            match *op {
                Op::Kick { share, slope } => {
                    // The last one of a step and the first one of the next are one.
                    kick = [if number == 0 { 2.0 * share } else { share }, slope];
                }
                Op::Move(share) => {
                    for (i, (axis, part)) in axes.iter().enumerate() {
                        let pass = |kick| {
                            move_pass(
                                gpu,
                                settings,
                                buffers,
                                (*axis, &along[*axis]),
                                part * share,
                                kick,
                                driven,
                            )
                        };
                        if i > 0 {
                            passes.push(pass(None));
                            continue;
                        }
                        if first.is_none() {
                            first = Some(pass(Some([0.5 * kick[0], kick[1]])));
                        }
                        passes.push(pass(Some(kick)));
                    }
                }
            }
        }
        // The step ends as it began.
        let end = match self.ops.last() {
            Some(Op::Kick { share, .. }) => *share,
            _ => 0.0,
        };
        let last = kick_pass(gpu, settings, buffers, [end, 0.0], driven);
        self.step = passes;
        self.last = last;
        if let Some(first) = first {
            self.first = first;
        }
    }

    /// The settings.
    pub fn settings(&self) -> &WaveSettings {
        &self.settings
    }

    /// Start again with this amplitude in each cell, at time 0.
    ///
    /// # Errors
    ///
    /// If there isn't one for each cell.
    pub fn restart(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        field: &[[f32; 2]],
    ) -> Result<(), WaveError> {
        self.settings.check_cells(field.len())?;
        gpu.record_write(encoder, &self.buffers.field, &scaled(&self.settings, field));
        encoder.clear_buffer(&self.buffers.caught, 0, None);
        self.steps = 0;
        Ok(())
    }

    /// Another potential from the next step on.
    ///
    /// # Errors
    ///
    /// If there isn't a value for each cell.
    pub fn set_potential(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        potential: &[f64],
    ) -> Result<(), WaveError> {
        self.settings.check_cells(potential.len())?;
        gpu.record_write(
            encoder,
            &self.buffers.world,
            &world(&self.settings, potential),
        );
        Ok(())
    }

    /// Hold a bump into the wave, or take it away.
    pub fn set_touch(&mut self, touch: Option<Touch>) {
        self.uniform.touch_energy = touch.map_or(0.0, |touch| touch.energy as f32);
        if let Some(touch) = touch {
            self.uniform.touch = touch.at.map(|x| x as f32);
            self.uniform.touch_width = touch.width as f32;
        }
        self.changed = true;
    }

    /// Multiply all magnetic fields that the settings have. A charge that is there while this
    /// changes gets a push, as it would from any field that changes.
    pub fn set_magnet(&mut self, factor: f64) {
        self.uniform.magnet = factor as f32;
        self.changed = true;
    }

    /// Pull at the particle, or stop that.
    pub fn set_drive(&mut self, gpu: &GpuContext, drive: Option<Drive>) {
        let other = drive.is_some() != self.drive.is_some();
        self.drive = drive;
        if let Some(drive) = drive {
            self.uniform.along = drive.along.map(|x| x as f32);
            self.changed = true;
        }
        if other {
            let along: Vec<Along> = (0..3)
                .filter(|axis| self.settings.size[*axis] > 1 || *axis == 0)
                .map(|axis| Along::new(self.settings.size, axis))
                .collect();
            self.set_passes(gpu, &along);
        }
    }

    /// Record `steps` steps.
    pub fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        self.settle(gpu, encoder);
        let kicks = self.ops.len() / 2 + 1;
        let mut left = steps as usize;
        while left > 0 {
            let some = left.min(PULLS / kicks - 1);
            left -= some;
            if let Some(drive) = self.drive {
                gpu.record_write(encoder, &self.buffers.clock, &self.pulls(drive, some));
            }
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wave"),
                timestamp_writes: None,
            });
            for step in 0..some {
                for (i, part) in self.step.iter().enumerate() {
                    let part = if step == 0 && i == 0 {
                        &self.first
                    } else {
                        part
                    };
                    part.encode(&mut pass);
                    if part.kicks && self.drive.is_some() {
                        self.tick.encode(&mut pass);
                    }
                }
            }
            self.last.encode(&mut pass);
            drop(pass);
            self.steps += some as u64;
        }
    }

    fn settle(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        if std::mem::take(&mut self.changed) {
            gpu.record_write(encoder, &self.buffers.uniform, &[self.uniform]);
        }
    }

    /// How hard the drive pulls in each part with a potential, after a 0 for the clock.
    fn pulls(&self, drive: Drive, steps: usize) -> Vec<f32> {
        let mut pulls = vec![0.0];
        let mut moved = self.steps as f64;
        for step in 0..=steps {
            let mut within = 0.0;
            for (i, op) in self.ops.iter().enumerate() {
                match op {
                    // The last one of a step is the first one of the next.
                    Op::Kick { .. } if i + 1 == self.ops.len() => {}
                    Op::Kick { .. } => {
                        let time = (moved + within) * self.settings.time_step;
                        let pull = drive.force * libm::cos(drive.frequency * time);
                        pulls.push(pull as f32);
                    }
                    Op::Move(share) => within += share,
                }
                if step == steps {
                    break;
                }
            }
            moved += 1.0;
        }
        pulls
    }

    /// The amplitude in each cell, as two `f32`. Cells along x are next to each other, then come
    /// y and z.
    pub fn field(&self) -> &wgpu::Buffer {
        &self.buffers.field
    }

    /// The chance for each cell that the particle was taken in there, by its volume. There is only
    /// one value if the grid has no strips that do so.
    pub fn caught(&self) -> &wgpu::Buffer {
        &self.buffers.caught
    }

    /// Time that has passed.
    pub fn time(&self) -> f64 {
        self.steps as f64 * self.settings.time_step
    }

    /// Steps recorded so far.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Record adding everything up. [`Wave::sums`] has the result.
    pub fn encode_totals(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.settle(gpu, encoder);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("totals"),
            timestamp_writes: None,
        });
        self.totals.iter().for_each(|part| part.encode(&mut pass));
    }

    /// Partial sums for [`Wave::totals`], all `f32`.
    pub fn sums(&self) -> &wgpu::Buffer {
        &self.buffers.sums
    }

    /// What the contents of [`Wave::sums`] say.
    pub fn totals(&self, sums: &[f32]) -> Totals {
        let settings = &self.settings;
        let mut totals = Totals::default();
        let mut squares = [0.0; 3];
        let mut left = sums;
        for along in (0..3)
            .filter(|axis| settings.size[*axis] > 1 || *axis == 0)
            .map(|axis| Along::new(settings.size, axis))
        {
            let (mine, rest) = left.split_at(sums_of(&along) as usize * 8);
            left = rest;
            let mut all = [0.0; 8];
            for part in mine.as_chunks::<8>().0 {
                for (sum, value) in all.iter_mut().zip(part) {
                    *sum += f64::from(*value);
                }
            }
            let [norm, at, square, potential, momentum, kinetic, caught, _] =
                all.map(|sum| sum * settings.volume());
            if along.axis == 0 {
                totals.norm = norm;
                totals.potential = potential;
                totals.caught = caught;
            }
            totals.position[along.axis] = at;
            squares[along.axis] = square;
            totals.momentum[along.axis] = momentum;
            totals.kinetic += kinetic;
        }
        finish(&mut totals, squares);
        totals
    }

    /// Add everything up now, and wait for it.
    ///
    /// # Errors
    ///
    /// If the device doesn't answer.
    pub fn read_totals(&mut self, gpu: &GpuContext) -> Result<Totals, WaveError> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.encode_totals(gpu, &mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
        let count = (self.buffers.sums.size() / 4) as usize;
        let sums = read_buffer(gpu, &self.buffers.sums, count)?;
        Ok(self.totals(&sums))
    }

    /// Read the amplitude in each cell, and wait for it.
    ///
    /// # Errors
    ///
    /// If the device doesn't answer.
    pub fn read_field(&self, gpu: &GpuContext) -> Result<Vec<[f32; 2]>, WaveError> {
        Ok(read_buffer(
            gpu,
            &self.buffers.field,
            self.settings.cells(),
        )?)
    }

    /// The magnetic fields.
    pub fn magnet(&self) -> &Magnet {
        &self.settings.magnet
    }
}

fn filled<T: Pod>(gpu: &GpuContext, label: &str, contents: &[T]) -> wgpu::Buffer {
    gpu.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(contents),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        })
}

fn has_loss(settings: &WaveSettings) -> bool {
    (0..3).any(|axis| settings.size[axis] > 1 && settings.margins[axis].iter().any(|m| *m > 0.0))
}

fn has_slope(settings: &WaveSettings) -> bool {
    let corrects = |op: &Op| matches!(op, Op::Kick { slope, .. } if *slope != 0.0);
    settings.splitting.ops().iter().any(corrects)
}

/// How many values the world has for each cell.
fn planes(settings: &WaveSettings) -> u64 {
    1 + u64::from(has_slope(settings)) + u64::from(has_loss(settings))
}

fn world(settings: &WaveSettings, potential: &[f64]) -> Vec<f32> {
    let mut world: Vec<f32> = potential.iter().map(|value| *value as f32).collect();
    if has_slope(settings) {
        world.extend(
            slopes(settings, potential)
                .iter()
                .map(|value| *value as f32),
        );
    }
    if has_loss(settings) {
        world.extend(settings.sample(|place| settings.loss(place) as f32));
    }
    world
}

fn scaled(settings: &WaveSettings, field: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let power = |value: &[f32; 2]| {
        let [a, b] = value.map(f64::from);
        a * a + b * b
    };
    let total: f64 = field.iter().map(power).sum();
    let by = 1.0 / libm::sqrt(total * settings.volume());
    let scale = |value: &[f32; 2]| value.map(|part| (f64::from(part) * by) as f32);
    field.iter().map(scale).collect()
}

fn angles(settings: &WaveSettings, axis: usize) -> Vec<f32> {
    if settings.magnet.is_off() {
        return vec![0.0];
    }
    settings.sample(|place| settings.magnet.angle(axis, place) as f32)
}

/// How many partial sums the lines along an axis give.
fn sums_of(along: &Along) -> u32 {
    let threads = if along.lines.long * along.lines.lines >= 256 {
        1
    } else {
        64
    };
    along.groups[0] * along.groups[1] * threads
}

fn source(settings: &WaveSettings, along: &Along, sums: u32, [kick, driven]: [bool; 2]) -> String {
    let cells = settings.cells();
    let slopes = if has_slope(settings) { cells } else { 0 };
    let losses = if has_loss(settings) {
        cells + slopes
    } else {
        0
    };
    let magnet = !settings.magnet.is_off();
    format!(
        "{}const SLOPES: u32 = {slopes}u;\nconst LOSSES: u32 = {losses}u;\n\
         const SUMS: u32 = {sums}u;\nconst KICK: bool = {kick};\n\
         const MAGNET: bool = {magnet};\nconst DRIVEN: bool = {driven};\n{}{}",
        along.wgsl(settings.size),
        along.lines.wgsl(0),
        include_str!("../shaders/wave.wgsl")
    )
}

/// The bindings that a potential needs. A shader has to get all buffers that it names, even if it
/// never comes to use them.
fn kick_bindings<'a>(buffers: &'a Buffers, op: &'a wgpu::Buffer) -> Vec<(u32, &'a wgpu::Buffer)> {
    vec![
        (1, &buffers.uniform),
        (2, &buffers.field),
        (4, &buffers.world),
        (5, &buffers.caught),
        (7, &buffers.clock),
        (8, op),
    ]
}

fn op_buffer(gpu: &GpuContext, settings: &WaveSettings, [share, slope]: [f64; 2]) -> wgpu::Buffer {
    let step = settings.time_step;
    let op = [share * step, slope * step * step / settings.mass, 0.0, 0.0];
    gpu.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("op"),
            contents: bytemuck::cast_slice(&op.map(|x| x as f32)),
            usage: wgpu::BufferUsages::UNIFORM,
        })
}

fn kick_pass(
    gpu: &GpuContext,
    settings: &WaveSettings,
    buffers: &Buffers,
    kick: [f64; 2],
    driven: bool,
) -> Pass {
    let along = Along::new(settings.size, 0);
    let pipeline = gpu.compute_pipeline(&source(settings, &along, 0, [true, driven]), "kick");
    let op = op_buffer(gpu, settings, kick);
    let [x, y, z] = settings.size;
    Pass {
        group: gpu.bind_group(&pipeline, &kick_bindings(buffers, &op)),
        pipeline,
        groups: [x.div_ceil(64), y, z],
        kicks: true,
    }
}

fn move_pass(
    gpu: &GpuContext,
    settings: &WaveSettings,
    buffers: &Buffers,
    (number, along): (usize, &Along),
    share: f64,
    kick: Option<[f64; 2]>,
    driven: bool,
) -> Pass {
    let driven = driven && kick.is_some();
    let source = source(settings, along, 0, [kick.is_some(), driven]);
    let pipeline = gpu.compute_pipeline(&source, "move_along");
    let long = along.lines.long;
    let phases = along.lines.phases(|wave| {
        let k = wave.rem_euclid(long.cast_signed()) as usize;
        let wave = wave_number(k, long as usize, settings.spacing);
        -wave * wave / (2.0 * settings.mass) * share * settings.time_step
    });
    let phases = filled(gpu, "phases", &phases);
    let turns = filled(gpu, "turns", &along.lines.turns());
    let op = op_buffer(gpu, settings, kick.unwrap_or_default());
    let mut bindings = kick_bindings(buffers, &op);
    bindings.extend([(0, &turns), (3, &phases), (6, &buffers.angles[number])]);
    let [x, y] = along.groups;
    Pass {
        group: gpu.bind_group(&pipeline, &bindings),
        pipeline,
        groups: [x, y, 1],
        kicks: kick.is_some(),
    }
}

fn tick_pass(gpu: &GpuContext, settings: &WaveSettings, buffers: &Buffers) -> Pass {
    let along = Along::new(settings.size, 0);
    let pipeline = gpu.compute_pipeline(&source(settings, &along, 0, [false; 2]), "tick");
    Pass {
        group: gpu.bind_group(&pipeline, &[(10, &buffers.clock)]),
        pipeline,
        groups: [1; 3],
        kicks: false,
    }
}

fn total_passes(
    gpu: &GpuContext,
    settings: &WaveSettings,
    buffers: &Buffers,
    along: &[Along],
) -> Vec<Pass> {
    let mut first = 0;
    along
        .iter()
        .enumerate()
        .map(|(number, along)| {
            let source = source(settings, along, first, [false; 2]);
            first += sums_of(along) * 8;
            let pipeline = gpu.compute_pipeline(&source, "total");
            let turns = filled(gpu, "turns", &along.lines.turns());
            let bindings = [
                (0, &turns),
                (1, &buffers.uniform),
                (2, &buffers.field),
                (4, &buffers.world),
                (5, &buffers.caught),
                (6, &buffers.angles[number]),
                (9, &buffers.sums),
            ];
            let [x, y] = along.groups;
            Pass {
                group: gpu.bind_group(&pipeline, &bindings),
                pipeline,
                groups: [x, y, 1],
                kicks: false,
            }
        })
        .collect()
}

const _: () = assert!(LONGEST == Lines::LONGEST);
