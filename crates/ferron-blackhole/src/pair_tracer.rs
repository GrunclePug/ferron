//! Two black holes that merge, as an eye near them would see it: the sky bent by both, and a small
//! disk around each.
//!
//! `shaders/pair.wgsl` follows a ray back for each pixel through the metric of [`crate::pair`],
//! which changes while the light is on its way. The holes at all times are a table on the graphics
//! card, so a picture for another time needs no more than its number. Stars and the Milky Way are put
//! behind as for a single hole.
//!
//! The disks ([`Merger::disks`]) are flat, thin and made for looks. How they glow for their
//! temperature, their motion and the pull of both holes is not chosen.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::GpuContext;
use glam::{DVec3, DVec4};

use crate::canvas::{Canvas, ROWS_WARM, constants, run, uniform};
use crate::gas::{SoftDisk, hottest};
use crate::gas_tracer::GasError;
use crate::merger::{JOINING, Merger, STEP};
use crate::pair::{LOST, Watcher};
use crate::rays::Kerr;
use crate::refine::{First, Refine};
use crate::sky::{SkyLook, Stars};
use crate::visible_tracer::{Colours, Writes, brightness};

/// `struct Settings` in `shaders/pair.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct Uniforms {
    eye: [f32; 4],
    base: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    ahead: [f32; 4],
    view: [f32; 4],
    time: [f32; 4],
    steps: [f32; 4],
    joining: [f32; 4],
    size: [u32; 4],
    now: [i32; 4],
}

const _: () = {
    assert!(size_of::<Uniforms>() == 176);
    assert!(std::mem::offset_of!(Uniforms, view) == 80);
    assert!(std::mem::offset_of!(Uniforms, size) == 144);
};

/// `history` in the shader: one hole at one time.
type Row = [[f32; 4]; 4];

/// The longest path in steps.
const MAX_STEPS: u32 = 600;
/// The table of temperatures ends at this radius, in masses of the hole.
const WIDEST: f64 = 40.0;
/// How long clouds in the disks last before others take their place.
const CLOUDS_LAST: f64 = 50.0;

/// Disks around both holes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmallDisks {
    /// Temperature of the heavier hole's disk where it is hottest. That of the lighter one is hotter
    /// by the fourth root of the ratio of the masses, as if both took in as much as they can.
    pub kelvin: f64,
    /// How uneven they are, from 0.
    pub roughness: f64,
}

/// What to draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairView {
    pub eye: Watcher,
    /// Angle of the shorter side of the picture.
    pub field: f64,
    pub disks: Option<SmallDisks>,
    /// A black body of this temperature in kelvin is drawn with a brightness of one.
    pub white: f64,
    pub sky: Option<SkyLook>,
    /// How fine steps are.
    pub fineness: f64,
}

/// Pictures of two black holes.
pub struct PairTracer {
    /// Without disks and with them. Each is made when it is needed.
    pipelines: [Option<(wgpu::ComputePipeline, Refine)>; 2],
    settings: wgpu::Buffer,
    canvas: Canvas,
    /// The holes at all times, how many rows that is, and when it begins.
    history: wgpu::Buffer,
    rows: usize,
    first: f64,
    /// When the holes start to become one, and when they are.
    joining: [f64; 2],
    masses: [f64; 2],
    spins: [f64; 2],
    /// What the tables of temperatures were made for.
    warm: Option<f64>,
}

impl PairTracer {
    /// What a device has to allow for pictures of this size.
    pub fn required_limits(width: u32, height: u32) -> wgpu::Limits {
        Canvas::required_limits(width, height)
    }

    /// Set up pictures of `size` pixels of these holes, in front of these stars.
    pub fn new(
        gpu: &GpuContext,
        size: [u32; 2],
        merger: &Merger,
        stars: Stars,
        colours: Colours,
    ) -> Result<Self, GasError> {
        let mut tracer = Self {
            pipelines: [None, None],
            settings: uniform(gpu, "pair-settings", size_of::<Uniforms>()),
            canvas: Canvas::new(gpu, size, stars, colours)?,
            history: gpu.storage_buffer("pair-history", 4),
            rows: 0,
            first: 0.0,
            joining: [0.0; 2],
            masses: [0.0; 2],
            spins: [0.0; 2],
            warm: None,
        };
        tracer.follow(gpu, merger);
        Ok(tracer)
    }

    /// Show other holes from now on.
    pub fn follow(&mut self, gpu: &GpuContext, merger: &Merger) {
        let rows = history(merger);
        self.rows = merger.rows();
        self.first = merger.first();
        self.joining = [merger.time - JOINING, merger.time + JOINING];
        self.masses = merger.masses.0;
        self.spins = merger.holes(0.0).map(|hole| hole.spin.length() / hole.mass);
        self.warm = None;
        let len = (rows.len() * size_of::<Row>() / 4) as u32;
        self.history = gpu.storage_buffer("pair-history", len);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.record_write(&mut encoder, &self.history, &rows);
        gpu.queue.submit(Some(encoder.finish()));
    }

    pub fn size(&self) -> [u32; 2] {
        self.canvas.size
    }

    /// Change the size of the picture. What is in it is lost.
    pub fn resize(&mut self, gpu: &GpuContext, size: [u32; 2]) -> Result<(), GasError> {
        self.canvas.resize(gpu, size)
    }

    /// The picture: linear light in the colours of Rec. 709, without an upper end.
    pub fn picture(&self) -> &wgpu::Texture {
        &self.canvas.picture
    }

    /// The light of the disks for each pixel as three `f32`, and how much gets through from behind.
    /// From a single ray in the middle of the pixel.
    pub fn glow(&self) -> &wgpu::Buffer {
        &self.canvas.glow
    }

    /// For the ray of each pixel, the direction of the sky that it ends in, and the frequency there
    /// over that at the eye. All zero where it doesn't get there.
    pub fn ways(&self) -> &wgpu::Buffer {
        &self.canvas.ways
    }

    /// Record a picture into [`PairTracer::picture`].
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        view: &PairView,
        mut writes: Writes<'_>,
    ) {
        self.write_settings(gpu, encoder, view);
        let kind = usize::from(view.disks.is_some());
        let (trace, refine) = &*self.pipelines[kind].get_or_insert_with(|| {
            let source = source(view.disks.is_some());
            let trace = gpu.compute_pipeline(&source, "visible");
            (trace, Refine::new(gpu, &source))
        });
        let canvas = &self.canvas;
        let mut buffers = vec![(0, &self.settings), (2, &canvas.glow), (3, &canvas.ways)];
        if view.disks.is_some() {
            buffers.push((1, &canvas.tables));
        }
        let group = gpu.bind_group(
            trace,
            &[
                (0, &self.settings),
                (1, &canvas.tables),
                (2, &canvas.glow),
                (3, &canvas.ways),
            ],
        );
        let holes = |pipeline: &wgpu::ComputePipeline| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pair-history"),
                layout: &pipeline.get_bind_group_layout(1),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.history.as_entire_binding(),
                }],
            })
        };
        let (name, groups) = ("pair-rays", canvas.groups());
        let bound = [&group, &holes(trace)];
        run(encoder, name, trace, &bound, writes.rays.take(), groups);
        let first = First {
            settings: &self.settings,
            light: &canvas.glow,
            tables: &canvas.tables,
        };
        let holes = |pipeline: &wgpu::ComputePipeline| Some(holes(pipeline));
        let refined = writes.refine.take();
        refine.encode(gpu, encoder, &first, &canvas.fine, holes, refined);
        canvas.finish(gpu, encoder, true, view.sky, writes);
    }

    fn write_settings(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        view: &PairView,
    ) {
        let eye = &view.eye;
        let size = self.canvas.size;
        let [width, height] = size.map(f64::from);
        // Rows before the first are the first, and after the last the last: far from both, any row
        // that is not on a whole number does.
        let row = (eye.time - self.first) / STEP;
        let whole = row.floor().clamp(-1e9, 1e9);
        let clouds = eye.time / CLOUDS_LAST;
        let down = |vector: DVec4| {
            let [time, x, y, z] = vector.to_array();
            [x, y, z, time].map(|part| part as f32)
        };
        let [base, right, up, ahead] = eye.lowered();
        let short = |place: DVec3| place.extend(0.0).as_vec4().to_array();
        let uniforms = Uniforms {
            eye: short(eye.place),
            base: down(base),
            right: down(right),
            up: down(up),
            ahead: down(ahead),
            view: [
                2.0 * libm::tan(0.5 * view.field) / width.min(height),
                0.5 * width,
                0.5 * height,
                (1.3 * eye.place.length()).max(100.0),
            ]
            .map(|part| part as f32),
            time: [
                1.0 / STEP,
                row - whole,
                (clouds - clouds.floor()) * CLOUDS_LAST,
                CLOUDS_LAST,
            ]
            .map(|part| part as f32),
            steps: [
                0.3 / view.fineness.max(0.05),
                view.disks.map_or(0.0, |disks| disks.roughness),
                1e-3,
                1.0 / brightness(view.white),
            ]
            .map(|part| part as f32),
            joining: [
                self.joining[0] - eye.time,
                self.joining[1] - eye.time,
                0.0,
                0.0,
            ]
            .map(|part| part as f32),
            size: [size[0], size[1], MAX_STEPS, self.rows as u32],
            now: [whole as i32, clouds.floor() as i32, 0, 0],
        };
        gpu.record_write(encoder, &self.settings, &[uniforms]);
        if let Some(disks) = view.disks
            && self.warm != Some(disks.kelvin)
        {
            let rows = self.warm_rows(disks.kelvin);
            gpu.record_write(encoder, &self.canvas.tables, &rows);
            self.warm = Some(disks.kelvin);
        }
    }

    /// Temperatures of both disks in kelvin, in even steps of the logarithm of the radius from the
    /// mass of the hole to [`WIDEST`] of it.
    fn warm_rows(&self, kelvin: f64) -> Vec<[f32; 4]> {
        let half = ROWS_WARM / 2;
        let mut rows = Vec::with_capacity(ROWS_WARM);
        for (mass, spin) in self.masses.iter().zip(self.spins) {
            let kerr = Kerr { spin };
            let disk = SoftDisk {
                kelvin: kelvin * libm::pow(self.masses[0] / mass, 0.25),
                height: 0.0,
                outer: WIDEST,
                depth: 1.0,
                roughness: 0.0,
            };
            let most = hottest(kerr);
            rows.extend((0..half).map(|row| {
                let radius = libm::pow(WIDEST, row as f64 / (half - 1) as f64);
                [disk.effective(kerr, most, radius) as f32, 0.0, 0.0, 0.0]
            }));
        }
        rows
    }
}

impl Watcher {
    /// Velocity, right, up and ahead with their index down.
    fn lowered(&self) -> [DVec4; 4] {
        [self.velocity, self.right, self.up, self.ahead].map(|vector| self.metric * vector)
    }
}

/// The holes at all times.
fn history(merger: &Merger) -> Vec<Row> {
    let mut rows = Vec::with_capacity(2 * merger.rows());
    let four = |vector: DVec3, last: f64| vector.extend(last).as_vec4().to_array();
    for index in 0..merger.rows() {
        let time = merger.first() + index as f64 * STEP;
        for (hole, disk) in merger.holes(time).iter().zip(merger.disks(time)) {
            rows.push([
                four(hole.place, hole.mass),
                four(hole.speed, hole.closest),
                four(hole.spin, disk.inner),
                four(disk.axis, disk.outer),
            ]);
        }
    }
    rows
}

fn source(disks: bool) -> String {
    format!(
        "const DISKS: bool = {disks};\nconst LOST: f32 = {LOST:?};\nconst LOG_WIDEST: f32 = {:?};\n{}{}",
        libm::log(WIDEST),
        constants(),
        concat!(
            include_str!("shaders/pair.wgsl"),
            include_str!("shaders/tables.wgsl"),
            include_str!("shaders/noise.wgsl"),
            include_str!("shaders/seen.wgsl"),
            include_str!("shaders/refine.wgsl"),
        ),
    )
}
