//! PET on the graphics card: decays in a [`Ring`], and the picture that the pairs of photons make.

use std::f64::consts::TAU;

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, RANDOM, wgpu};

use crate::nearby::Nearby;
use crate::ring::WIDTH;
use crate::xray::{GpuBody, limits_for};
use crate::{APART, Body, ELECTRON, LIGHT, Matter, RadiationError, Ring, Space, Tracer, Uptake};

/// The same as in `pet.wgsl`.
const ENERGIES: usize = 512;
const REACHES: usize = 256;
const LINE_BINS: [u32; 4] = [32, 12, 24, 20];
const TALLIES: u32 = 4;

/// Pairs are in this many parts, by the number of their decay.
pub const PARTS: u32 = 8;

/// The most bodies on a line that a picture takes into account, and the most matters.
const MOST_MATTERS: usize = 16;
const MOST_BODIES: usize = 256;

/// `Ring` in `pet_ring.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuRing {
    modules: [u32; 2],
    crystals: [u32; 2],
    size: [f32; 3],
    is_flat: u32,
    half_module: [f32; 2],
    radius: f32,
    outside: f32,
    half_long: f32,
    pitch: f32,
    line_wide: f32,
    line_long: f32,
}

impl GpuRing {
    fn new(ring: &Ring, space: &Space) -> Self {
        // Lines that pass everything inside don't matter.
        let first = &space.bodies[0];
        let wide = libm::hypot(first.center()[0], first.center()[1]) + widest(first);
        Self {
            modules: ring.modules,
            crystals: ring.crystals,
            size: ring.size.map(|v| v as f32),
            is_flat: u32::from(space.flat),
            half_module: ring.half_module().map(|v| v as f32),
            radius: ring.radius as f32,
            outside: ring.outside() as f32,
            half_long: ring.half_length() as f32,
            pitch: ring.pitch as f32,
            line_wide: (1.02 * wide) as f32,
            line_long: (1.02 * wide + 0.03) as f32,
        }
    }
}

/// How far a body gets from its middle across z, if it stands upright, and at most if not \[m\].
fn widest(body: &Body) -> f64 {
    let [x, y, z] = body.size();
    if body.axes()[2][2].abs() > 1.0 - 1e-9 {
        let block = body.shape == crate::Shape::Block;
        return if block { libm::hypot(x, y) } else { x.max(y) };
    }
    body.reach().max(z)
}

/// `Settings` in `pet.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuDecays {
    ring: GpuRing,
    block: [u32; 2],
    window: [f32; 2],
    seed: u32,
    first: [u32; 2],
    decays: u32,
    bodies: u32,
    sources: u32,
    room: u32,
    crystal: u32,
    least: f32,
    energy_blur: f32,
    time_blur: f32,
    apart: f32,
    aim: f32,
    now: f32,
    _pad: [f32; 2],
    low: [f32; 3],
    _pad2: f32,
    scale: [f32; 3],
    _pad3: f32,
    cells: [u32; 3],
    _pad4: u32,
}

const _: () = assert!(size_of::<GpuRing>() == 64);
const _: () = assert!(size_of::<GpuDecays>() == 192);

/// How a scan is taken.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PetSettings {
    /// Pairs that can be kept. Later ones are counted, but not kept.
    pub room: u32,
    pub seed: u32,
}

impl Default for PetSettings {
    fn default() -> Self {
        Self {
            room: 1 << 22,
            seed: 1,
        }
    }
}

impl PetSettings {
    /// What a device needs.
    pub fn required_limits(&self) -> wgpu::Limits {
        limits_for(2 * u64::from(self.room))
    }
}

/// What came of the decays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PetTally {
    /// Both photons were seen.
    pub pairs: u32,
    /// At least one of these was turned on its way.
    pub turned: u32,
    /// The first photon wasn't seen, and nobody asked about the second.
    pub first_lost: u32,
    /// Only the first one was seen.
    pub second_lost: u32,
}

impl PetTally {
    /// From the words of [`Pet::tally`].
    pub fn read(words: &[u32]) -> Self {
        Self {
            pairs: words[0],
            turned: words[1],
            first_lost: words[2],
            second_lost: words[3],
        }
    }

    /// The share of all decays that made a pair.
    pub fn share(&self) -> f64 {
        f64::from(self.pairs) / self.decays().max(1) as f64
    }

    /// All decays.
    pub fn decays(&self) -> u64 {
        [self.pairs, self.first_lost, self.second_lost]
            .iter()
            .map(|v| u64::from(*v))
            .sum()
    }
}

/// Two photons that came at the same time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PetPair {
    /// Which crystals saw them.
    pub crystals: [u32; 2],
    /// How much later the first of these did \[ns\], as it was measured.
    pub late: f64,
    /// At least one of the photons was turned on its way. A real scanner doesn't know that.
    pub turned: bool,
}

impl PetPair {
    /// From two words of [`Pet::pairs`], as `unpack` in `pet_ring.wgsl`.
    pub fn read([first, second]: [u32; 2]) -> Self {
        let ticks = (first >> 20) | ((second >> 20 & 15) << 12);
        Self {
            crystals: [first & 0xF_FFFF, second & 0xF_FFFF],
            late: (f64::from(ticks) - 32_768.0) * 8.0 / 65_536.0,
            turned: second >> 27 & 1 == 1,
        }
    }
}

/// Decays in a ring of crystals, and the list of the pairs that it saw.
pub struct Pet {
    settings: PetSettings,
    uniform: GpuDecays,
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    settings_buffer: wgpu::Buffer,
    pairs: wgpu::Buffer,
    tally: wgpu::Buffer,
    crystals: wgpu::Buffer,
    shares: wgpu::Buffer,
    done: u64,
    aim: f64,
}

impl Pet {
    /// `space` is what is in the ring, without the ring.
    ///
    /// # Errors
    ///
    /// If the space doesn't fit into the ring, the uptake isn't one of the space, there are too many bodies,
    /// or the device has no room.
    pub fn new(
        gpu: &GpuContext,
        ring: &Ring,
        space: &Space,
        uptake: &Uptake,
        settings: PetSettings,
    ) -> Result<Self, RadiationError> {
        // It checks both.
        ring.around(space)?;
        gpu.require_limits(&settings.required_limits())?;
        if ring.count() >= 1 << 20 {
            return Err(RadiationError::Settings(
                "a ring has less than a million crystals",
            ));
        }
        if space.bodies.len() > MOST_BODIES || space.matters.len() > MOST_MATTERS {
            return Err(RadiationError::Settings(
                "a scan has up to 256 bodies and 16 kinds of matter",
            ));
        }
        if settings.room == 0 {
            return Err(RadiationError::Settings("a scan needs room for pairs"));
        }
        let sources = uptake.shares(space)?;
        let mut words: Vec<f32> = vec![];
        let rates = |matter: &Matter, i: usize| {
            // Photons that whole atoms turn keep their energy and nearly their way.
            let [_, incoherent, swallowed, ..] = matter.photon_rates(1e-3 * (i.max(1)) as f64);
            [incoherent + swallowed, swallowed]
        };
        for matter in space.matters.iter().chain([&ring.matter]) {
            for i in 0..ENERGIES {
                let [whole, swallowed] = rates(matter, i);
                words.extend([whole as f32, (swallowed / whole) as f32]);
            }
        }
        for i in 0..ENERGIES {
            // Rates between two rows are never above the larger one of them.
            let own = space.matters.iter().map(|matter| {
                let next = rates(matter, (i + 1).min(ENERGIES - 1))[0];
                rates(matter, i)[0].max(next)
            });
            words.push(1.0001 * own.fold(0.0, f64::max) as f32);
        }
        words.extend(reaches(&uptake.tracer, space.flat)?);
        for (share, body) in &sources {
            words.extend([*share as f32, *body as f32]);
        }

        let settings_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pet settings"),
            size: size_of::<GpuDecays>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bodies = gpu.storage_buffer("pet bodies", 20 * space.bodies.len() as u32);
        let tables = gpu.storage_buffer("pet tables", words.len() as u32);
        let pairs = gpu.storage_buffer("pet pairs", 2 * settings.room);
        let tally = gpu.storage_buffer("pet tally", TALLIES);
        let crystals = gpu.storage_buffer("pet crystals", 2 * ring.count());
        let shares = gpu.storage_buffer("pet shares", 2 * LINE_BINS.iter().product::<u32>());
        let nearby = Nearby::new(space);
        let lists = gpu.storage_buffer("pet nearby bodies", nearby.words.len() as u32);
        let rows: Vec<GpuBody> = space.bodies.iter().map(GpuBody::new).collect();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.record_write(&mut encoder, &bodies, &rows);
        gpu.record_write(&mut encoder, &tables, &words);
        gpu.record_write(&mut encoder, &lists, &nearby.words);
        gpu.queue.submit(Some(encoder.finish()));
        let source = format!(
            "{RANDOM}{}{}",
            include_str!("shaders/pet_ring.wgsl"),
            include_str!("shaders/pet.wgsl")
        );
        let pipeline = gpu.compute_pipeline(&source, "decay");
        let group = gpu.bind_group(
            &pipeline,
            &[
                (0, &settings_buffer),
                (1, &bodies),
                (2, &tables),
                (3, &pairs),
                (4, &tally),
                (5, &crystals),
                (6, &shares),
                (7, &lists),
            ],
        );
        Ok(Self {
            uniform: GpuDecays {
                ring: GpuRing::new(ring, space),
                block: ring.block,
                window: ring.window.map(|v| v as f32),
                seed: settings.seed,
                first: [0; 2],
                decays: 0,
                bodies: space.bodies.len() as u32,
                sources: sources.len() as u32,
                room: settings.room,
                crystal: space.matters.len() as u32,
                least: least(ring) as f32,
                energy_blur: ring.energy_blur(1.0) as f32,
                time_blur: ring.time_blur() as f32,
                apart: (APART / WIDTH) as f32,
                aim: 1.0,
                now: 0.0,
                _pad: [0.0; 2],
                low: nearby.low.map(|v| v as f32),
                _pad2: 0.0,
                scale: nearby.scale.map(|v| v as f32),
                _pad3: 0.0,
                cells: nearby.cells,
                _pad4: 0,
            },
            settings,
            pipeline,
            group,
            settings_buffer,
            pairs,
            tally,
            crystals,
            shares,
            done: 0,
            aim: 1.0,
        })
    }

    /// Forget all pairs. The next decays are others than before if `on` is true, and else the same.
    pub fn restart(&mut self, encoder: &mut wgpu::CommandEncoder, on: bool) {
        for buffer in [&self.tally, &self.crystals, &self.shares] {
            encoder.clear_buffer(buffer, 0, None);
        }
        if !on {
            self.done = 0;
        }
    }

    /// Record decays. Crystals write down `now` as the time when they saw something.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        decays: u32,
        now: f32,
    ) {
        self.uniform.first = [self.done as u32, (self.done >> 32) as u32];
        self.uniform.decays = decays;
        self.uniform.now = now;
        self.uniform.aim = self.aim as f32;
        gpu.record_write(encoder, &self.settings_buffer, &[self.uniform]);
        let groups = decays.div_ceil(64);
        // A row has up to 65535.
        let rows = groups.div_ceil(65_535).max(1);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(groups.div_ceil(rows), rows, 1);
        drop(pass);
        self.done += u64::from(decays);
    }

    /// Decays so far.
    pub fn decays(&self) -> u64 {
        self.done
    }

    pub fn settings(&self) -> &PetSettings {
        &self.settings
    }

    /// Four `u32` for [`PetTally::read`]. They start again at 0 after four billion.
    pub fn tally(&self) -> &wgpu::Buffer {
        &self.tally
    }

    /// Two `u32` for each pair, for [`PetPair::read`]. They come in any order.
    pub fn pairs(&self) -> &wgpu::Buffer {
        &self.pairs
    }

    /// Two `u32` for each crystal: how many photons it saw, and the bits of the `f32` that was the time when
    /// it saw the last one.
    pub fn crystals(&self) -> &wgpu::Buffer {
        &self.crystals
    }
}

/// A photon with less energy than this isn't seen, even with four standard deviations of luck \[MeV\].
fn least(ring: &Ring) -> f64 {
    let (mut low, mut high) = (0.0, ring.window[0]);
    for _ in 0..50 {
        let middle = 0.5 * (low + high);
        if middle + 4.0 * ring.energy_blur(middle) < ring.window[0] {
            low = middle;
        } else {
            high = middle;
        }
    }
    low
}

/// How far positrons get in water \[m\], from the least to the most in equal shares.
fn reaches(tracer: &Tracer, flat: bool) -> Result<Vec<f32>, RadiationError> {
    const COUNT: usize = 16_384;
    let ends = tracer.ways(&Matter::water(), flat, COUNT as u64, 11)?;
    let mut far: Vec<f64> = ends
        .iter()
        .map(|end| (end[0] * end[0] + end[1] * end[1] + end[2] * end[2]).sqrt())
        .collect();
    far.sort_by(f64::total_cmp);
    Ok((0..REACHES)
        .map(|i| far[i * (COUNT - 1) / (REACHES - 1)] as f32)
        .collect())
}

/// `Settings` in `pet_picture.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuPicture {
    ring: GpuRing,
    cells: [u32; 3],
    bodies: u32,
    cell: f32,
    spread: f32,
    stop: f32,
    part: u32,
    turn: u32,
    room: u32,
    pairs: u32,
    correct: u32,
    whole: f32,
    many: f32,
    share: f32,
    radius: f32,
}

const _: () = assert!(size_of::<GpuPicture>() == 128);

/// `Cells` in `pet_cells.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuCells {
    size: [u32; 3],
    axis: u32,
    many: f32,
    share: f32,
    sigma: f32,
    radius: f32,
}

const _: () = assert!(size_of::<GpuCells>() == 32);

/// What a picture is made of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PetPictureSettings {
    /// In 2D the last is 1.
    pub cells: [u32; 3],
    /// How wide they are \[m\].
    pub cell: f64,
    /// Whether the times of the photons are used.
    pub times: bool,
    /// Whether the picture knows how many pairs that were turned on their way to expect on each kind of
    /// line. The scan counted them. A real scanner has to work it out.
    pub correct: bool,
    /// What the crystals can't tell apart anyway: the full width at half height \[m\]. The picture is not
    /// finer than this.
    pub fine: f64,
    /// Decays that say how well each cell is seen. Their error stays in the picture.
    pub decays: u32,
}

impl Default for PetPictureSettings {
    fn default() -> Self {
        Self {
            cells: [200, 200, 131],
            cell: 2e-3,
            times: true,
            correct: true,
            fine: 4e-3,
            decays: 1 << 25,
        }
    }
}

impl PetPictureSettings {
    fn many(&self) -> u64 {
        self.cells.iter().map(|v| u64::from(*v)).product()
    }

    /// What a device needs.
    pub fn required_limits(&self) -> wgpu::Limits {
        limits_for(self.many())
    }
}

/// Decays in one submission of the scan that says how well cells are seen, and room for its pairs.
const TOGETHER: u32 = 1 << 21;

/// How well times are known in that scan \[ns\].
const EVERYWHERE_TIME: f64 = 0.2;

/// The picture that explains the pairs of a scan best.
///
/// It gets better with each step: ordered subsets (Hudson and Larkin 1994) of a list of pairs, each with
/// its own line and the place on it that the times say.
pub struct PetPicture {
    settings: PetPictureSettings,
    uniform: GpuPicture,
    settings_buffer: wgpu::Buffer,
    cells_buffer: wgpu::Buffer,
    /// How well each cell is seen: the share of its decays that make a straight pair.
    seen: wgpu::Buffer,
    /// The picture, and the same as smooth as it can be.
    raw: wgpu::Buffer,
    smooth: wgpu::Buffer,
    spare: [wgpu::Buffer; 2],
    sums: wgpu::Buffer,
    /// For each bin of lines: how many turned pairs a line expects, and what came through of the tracer
    /// that is everywhere.
    haze: wgpu::Buffer,
    open: wgpu::Buffer,
    bodies: wgpu::Buffer,
    stops: wgpu::Buffer,
    see: wgpu::ComputePipeline,
    compare: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    blur: wgpu::ComputePipeline,
    begin: wgpu::ComputePipeline,
    improve: wgpu::ComputePipeline,
    turned: wgpu::ComputePipeline,
    /// A tracer that is everywhere, with nothing in the way.
    everywhere: Pet,
    /// Its decays for each cell, in one submission.
    dense: f64,
    steps: u32,
}

impl PetPicture {
    /// `space` is what is in the ring, and in the way of photons. A real scanner knows it from a CT scan.
    ///
    /// # Errors
    ///
    /// If the picture doesn't fit into the ring, or the device has no room.
    pub fn new(
        gpu: &GpuContext,
        ring: &Ring,
        space: &Space,
        settings: PetPictureSettings,
        seed: u32,
    ) -> Result<Self, RadiationError> {
        gpu.require_limits(&settings.required_limits())?;
        let half = settings.cells.map(|v| 0.5 * f64::from(v) * settings.cell);
        let corner = libm::hypot(half[0], half[1]);
        if settings.many() == 0
            || !(settings.cell > 0.0 && settings.fine >= 0.0)
            || corner + 0.05 >= ring.radius
            || (space.flat && settings.cells[2] != 1)
        {
            return Err(RadiationError::Settings(
                "a picture needs cells, and has to fit into the ring",
            ));
        }
        // The tracer goes further than the picture, as far as the times can be wrong. These are finer than
        // the real ones, which makes no difference for how well cells are seen.
        let fine = Ring {
            time: EVERYWHERE_TIME,
            ..ring.clone()
        };
        let edge = 3.2 * LIGHT * 0.5 * fine.time / WIDTH;
        let [wide, long] = [corner + edge, half[2] + edge];
        let nothing = Matter::air(1e-9);
        let mut tube = Space::new(vec![nothing], vec![Body::tube(0, wide, long)])?;
        tube.flat = space.flat;
        let uptake = Uptake {
            tracer: Tracer::FLUORINE,
            amounts: vec![1.0],
        };
        let mut everywhere = Pet::new(
            gpu,
            &fine,
            &tube,
            &uptake,
            PetSettings {
                // Up to an eighth of the decays with a good aim make a pair.
                room: TOGETHER / 2,
                seed: seed ^ 0x5EE5_5EE5,
            },
        )?;
        // No straight pair is steeper than this.
        let across = 2.0 * (ring.radius * ring.radius - wide * wide).sqrt();
        let steep = 2.0 * ring.half_length() / across;
        everywhere.aim = if space.flat {
            1.0
        } else {
            (steep / (1.0 + steep * steep).sqrt() + 0.02).min(1.0)
        };
        let volume = if space.flat {
            0.5 * TAU * wide * wide / (settings.cell * settings.cell)
        } else {
            TAU * wide * wide * long / (settings.cell * settings.cell * settings.cell)
        };
        let dense = f64::from(TOGETHER) / everywhere.aim / volume;

        let many = settings.many() as u32;
        let uniform_buffer = |label, size: usize| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let bodies = gpu.storage_buffer("pet picture bodies", 20 * space.bodies.len() as u32);
        let stops = gpu.storage_buffer("pet picture stops", MOST_MATTERS as u32);
        let at_511 = |matter: &Matter| {
            let [_, incoherent, swallowed, ..] = matter.photon_rates(ELECTRON);
            (incoherent + swallowed) as f32
        };
        let mut stop: Vec<f32> = space.matters.iter().map(at_511).collect();
        stop.resize(MOST_MATTERS, 0.0);
        let rows: Vec<GpuBody> = space.bodies.iter().map(GpuBody::new).collect();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.record_write(&mut encoder, &bodies, &rows);
        gpu.record_write(&mut encoder, &stops, &stop);
        gpu.queue.submit(Some(encoder.finish()));

        let lines = format!(
            "{RANDOM}{}{}",
            include_str!("shaders/pet_ring.wgsl"),
            include_str!("shaders/pet_picture.wgsl")
        );
        let cells = include_str!("shaders/pet_cells.wgsl");
        Ok(Self {
            uniform: GpuPicture {
                ring: GpuRing::new(ring, space),
                cells: settings.cells,
                bodies: space.bodies.len() as u32,
                cell: settings.cell as f32,
                spread: 0.0,
                stop: at_511(&ring.matter),
                part: PARTS,
                turn: seed,
                room: 0,
                pairs: 1,
                correct: 0,
                whole: 1.0,
                many: many as f32,
                share: 1.0,
                radius: 0.0,
            },
            settings_buffer: uniform_buffer("pet picture settings", size_of::<GpuPicture>()),
            cells_buffer: uniform_buffer("pet picture cells", size_of::<GpuCells>()),
            seen: gpu.storage_buffer("how well cells are seen", many),
            raw: gpu.storage_buffer("pet picture", many),
            smooth: gpu.storage_buffer("smooth pet picture", many),
            spare: [0; 2].map(|_| gpu.storage_buffer("spare pet picture", many)),
            sums: gpu.storage_buffer("sums of a pet picture", many),
            haze: gpu.storage_buffer("turned pairs on lines", LINE_BINS.iter().product()),
            open: gpu.storage_buffer("open lines", LINE_BINS.iter().product()),
            bodies,
            stops,
            see: gpu.compute_pipeline(&lines, "see"),
            compare: gpu.compute_pipeline(&lines, "compare"),
            gather: gpu.compute_pipeline(cells, "gather"),
            blur: gpu.compute_pipeline(cells, "blur"),
            begin: gpu.compute_pipeline(cells, "begin"),
            improve: gpu.compute_pipeline(cells, "improve"),
            turned: gpu.compute_pipeline(cells, "expect_turned"),
            everywhere,
            dense,
            settings,
            steps: 0,
        })
    }

    /// How far off a place on a line may be because the times are \[m\]: a standard deviation.
    fn spread(ring_time: f64) -> f64 {
        0.5 * LIGHT * ring_time / WIDTH
    }

    /// The sum of the weights on a line of the tracer that is everywhere, and how many submissions it has.
    fn everywhere_unit(&self) -> (f64, f64) {
        let whole = Self::spread(EVERYWHERE_TIME) * TAU.sqrt() / self.settings.cell;
        let rounds = (self.everywhere.decays() / u64::from(TOGETHER)) as f64;
        (whole, rounds)
    }

    /// Record a part of the scan that says how well each cell is seen. It has to come before the first
    /// step, until this says that nothing is left to do.
    pub fn prepare(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) -> bool {
        let done = self.everywhere.decays();
        if done >= u64::from(self.settings.decays) {
            return false;
        }
        self.everywhere.restart(encoder, true);
        self.everywhere.encode(gpu, encoder, TOGETHER, 0.0);
        let mut uniform = self.uniform;
        let spread = Self::spread(EVERYWHERE_TIME);
        uniform.spread = spread as f32;
        uniform.room = self.everywhere.settings.room;
        uniform.turn = (done / u64::from(TOGETHER)) as u32;
        gpu.record_write(encoder, &self.settings_buffer, &[uniform]);
        let group = self.lines(gpu, &self.see, &self.everywhere, false);
        run(
            encoder,
            &self.see,
            &group,
            [uniform.room.div_ceil(64), 1, 1],
        );
        if self.everywhere.decays() >= u64::from(self.settings.decays) {
            let (whole, rounds) = self.everywhere_unit();
            self.gather(gpu, encoder);
            // As smooth as how well cells are seen, which is without steps.
            self.blur(gpu, encoder, 7e-3 / self.settings.cell);
            self.scale(gpu, encoder, 1.0 / (whole * self.dense * rounds));
        }
        true
    }

    /// Begin with a picture that is the same everywhere.
    pub fn restart(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.steps = 0;
        self.write(gpu, encoder, 0, 0.0, 1.0);
        for picture in [&self.raw, &self.smooth] {
            self.cells(gpu, encoder, &self.begin, &[(2, picture)]);
        }
    }

    /// Record a step: make the picture agree better with a part of the pairs of `scan`, or with all if it is
    /// [`PARTS`]. `time` is how well the ring measures times \[ns\].
    pub fn step(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        scan: &Pet,
        part: u32,
        time: f64,
    ) {
        let settings = self.settings;
        let mut uniform = self.uniform;
        // Pairs have one eighth of their lines at random places in the crystals, so it is a bit wider.
        let spread = Self::spread(time);
        let timed = settings.times && spread > 0.0;
        uniform.spread = if timed { spread as f32 } else { 0.0 };
        uniform.part = part;
        uniform.room = scan.settings.room;
        uniform.pairs = 16;
        uniform.correct = u32::from(settings.correct);
        uniform.turn = uniform.turn.wrapping_add(1 + self.steps);
        let whole = if timed {
            spread * TAU.sqrt() / settings.cell
        } else {
            f64::from(settings.cells[0])
        };
        uniform.whole = whole as f32;
        gpu.record_write(encoder, &self.settings_buffer, &[uniform]);
        if settings.correct {
            // The tracer that is everywhere says what a line sees of one decay in each cell. What it
            // expects from the picture is the sum of the weights along it, or of all of it without times.
            let along = if timed {
                whole
            } else {
                2.0 * f64::from(uniform.ring.line_long) / settings.cell
            };
            let (_, rounds) = self.everywhere_unit();
            let each = settings.many() as f64 / scan.done.max(1) as f64;
            let share = each * along * self.dense * rounds;
            self.write(gpu, encoder, u32::from(!timed), 0.0, share);
            let entries = [
                (0, &self.cells_buffer),
                (2, &self.haze),
                (5, &scan.shares),
                (6, &self.open),
            ];
            let group = gpu.bind_group(&self.turned, &entries);
            let bins = LINE_BINS.iter().product::<u32>();
            run(encoder, &self.turned, &group, [bins.div_ceil(64), 1, 1]);
        }
        let group = self.lines(gpu, &self.compare, scan, true);
        let groups = scan.settings.room.div_ceil(16 * 64);
        run(encoder, &self.compare, &group, [groups, 1, 1]);
        self.gather(gpu, encoder);
        let sigma = settings.fine / WIDTH / settings.cell;
        self.blur(gpu, encoder, sigma);
        // The picture has 1 in each cell if all decays were spread evenly.
        let parts = if part < PARTS { f64::from(PARTS) } else { 1.0 };
        let decays = scan.done as f64 / parts;
        let share = settings.many() as f64 / (whole * decays.max(1.0));
        self.write(gpu, encoder, 0, 0.0, share);
        let entries = [(1, &self.spare[0]), (2, &self.raw), (4, &self.seen)];
        self.cells(gpu, encoder, &self.improve, &entries);
        // Blurring goes back and forth between the spare ones.
        let bytes = self.raw.size();
        encoder.copy_buffer_to_buffer(&self.raw, 0, &self.spare[0], 0, bytes);
        self.blur(gpu, encoder, sigma);
        encoder.copy_buffer_to_buffer(&self.spare[0], 0, &self.smooth, 0, bytes);
        self.steps += 1;
    }

    pub fn settings(&self) -> &PetPictureSettings {
        &self.settings
    }

    /// Steps since the last start.
    pub fn steps(&self) -> u32 {
        self.steps
    }

    /// One `f32` for each cell: how much of the tracer it has, over what each had if all decays were spread
    /// evenly over the picture. x goes fastest, and z slowest.
    pub fn picture(&self) -> &wgpu::Buffer {
        &self.smooth
    }

    /// One `f32` for each cell: the share of its decays that make a pair of photons that came straight.
    pub fn seen(&self) -> &wgpu::Buffer {
        &self.seen
    }

    /// What a cell with 1 in the picture has \[Bq/ml\], if all of the tracer together has an activity \[Bq\].
    /// In 2D cells are `thick` \[m\].
    pub fn unit(&self, activity: f64, thick: Option<f64>) -> f64 {
        let cell = self.settings.cell;
        let volume = cell * cell * thick.unwrap_or(cell);
        activity / self.settings.many() as f64 / (1e6 * volume)
    }

    fn write(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        axis: u32,
        sigma: f64,
        share: f64,
    ) {
        let settings = &self.settings;
        gpu.record_write(
            encoder,
            &self.cells_buffer,
            &[GpuCells {
                size: settings.cells,
                axis,
                many: settings.many() as f32,
                share: share as f32,
                sigma: sigma as f32,
                radius: 0.5 * settings.cells[0].min(settings.cells[1]) as f32,
            }],
        );
    }

    /// Run something for each cell.
    fn cells(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        entries: &[(u32, &wgpu::Buffer)],
    ) {
        let mut all = vec![(0, &self.cells_buffer)];
        all.extend_from_slice(entries);
        let group = gpu.bind_group(pipeline, &all);
        run(
            encoder,
            pipeline,
            &group,
            self.settings.cells.map(|v| v.div_ceil(4)),
        );
    }

    /// Put the sums into the first spare picture.
    fn gather(&self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.write(gpu, encoder, 0, 0.0, 1.0);
        let entries = [(2, &self.spare[0]), (3, &self.sums)];
        self.cells(gpu, encoder, &self.gather, &entries);
    }

    /// Blur the first spare picture. `sigma` is in cells.
    fn blur(&self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, sigma: f64) {
        let [a, b] = &self.spare;
        let mut turned = false;
        for axis in 0..3 {
            if self.settings.cells[axis] == 1 || sigma <= 0.0 {
                continue;
            }
            self.write(gpu, encoder, axis as u32, sigma, 1.0);
            let (before, after) = if turned { (b, a) } else { (a, b) };
            self.cells(gpu, encoder, &self.blur, &[(1, before), (2, after)]);
            turned = !turned;
        }
        if turned {
            encoder.copy_buffer_to_buffer(b, 0, a, 0, a.size());
        }
    }

    /// Keep the first spare picture as how well cells are seen, times something.
    fn scale(&self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, share: f64) {
        self.write(gpu, encoder, 0, 0.0, share);
        // `improve` divides by `seen` and multiplies what is there, so both are 1 at first.
        let ones = gpu.storage_buffer("ones", self.settings.many() as u32);
        let own: Vec<f32> = vec![1.0; self.settings.many() as usize];
        gpu.record_write(encoder, &ones, &own);
        gpu.record_write(encoder, &self.seen, &own);
        let entries = [(1, &self.spare[0]), (2, &self.seen), (4, &ones)];
        self.cells(gpu, encoder, &self.improve, &entries);
    }

    fn lines(
        &self,
        gpu: &GpuContext,
        pipeline: &wgpu::ComputePipeline,
        scan: &Pet,
        compare: bool,
    ) -> wgpu::BindGroup {
        let mut entries = vec![
            (0, &self.settings_buffer),
            (1, &scan.pairs),
            (2, &scan.tally),
            (4, &self.sums),
        ];
        if compare {
            entries.extend([(3, &self.smooth), (5, &self.haze)]);
        } else {
            entries.extend([(6, &self.bodies), (7, &self.stops), (8, &self.open)]);
        }
        gpu.bind_group(pipeline, &entries)
    }
}

fn run(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    group: &wgpu::BindGroup,
    [x, y, z]: [u32; 3],
) {
    let mut pass = encoder.begin_compute_pass(&Default::default());
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups(x, y, z);
}
