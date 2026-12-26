//! Pictures of gas around a black hole on the graphics card.
//!
//! One ray for each pixel goes back from the eye and gathers light on its way through the gas,
//! nearest first, so it can stop where no more light gets through. The paths are those of
//! [`rays`](crate::rays), the gas is that of [`gas`](crate::gas) or [`cells`](crate::cells), and
//! [`reference`](crate::reference) does the same slowly.

use std::f64::consts::{PI, TAU};

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, GpuError};
use glam::{DMat4, DVec4};

use crate::cells::{CellGrid, Plasma};
use crate::gas::{Blob, MAX_BLOBS, Radio, Shape};
use crate::kerr::r_isco;
use crate::observer::Observer;
use crate::rays::{Kerr, Place, compass};
use crate::synchrotron::{
    CHARGE, ELECTRON, Electrons, LIGHT, PLANCK, PROTON, bessel, faraday, planck,
};

/// `struct Settings` in `shaders/settings.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct Uniforms {
    hole: [f32; 4],
    eye: [f32; 4],
    velocity: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    ahead: [f32; 4],
    view: [f32; 4],
    /// Over a gauss and for a temperature of one, how many critical frequencies the frequency at
    /// the eye is; light of one electron in a cm³ on one unit of length; `hν / (m c²)`; and
    /// `2 h ν³ / c²`.
    light: [f32; 4],
    /// How fast one electron in a cm³ and one gauss turn polarisation, and the frequency of an
    /// electron around one gauss over that at the eye.
    turn: [f32; 4],
    steps: [f32; 4],
    size: [u32; 4],
    gas: [[f32; 4]; 6],
    blobs: [[f32; 4]; 2 * MAX_BLOBS],
}

const _: () = {
    assert!(size_of::<Uniforms>() == 16 * (11 + 6 + 8));
    assert!(std::mem::offset_of!(Uniforms, light) == 112);
    assert!(std::mem::offset_of!(Uniforms, size) == 160);
    assert!(std::mem::offset_of!(Uniforms, gas) == 176);
    assert!(std::mem::offset_of!(Uniforms, blobs) == 272);
};

/// Rows of the table for `θ` in cells, for the temperature of electrons, and for the frequency.
const ROWS_SQUEEZE: usize = 1024;
const ROWS_HEAT: usize = 256;
const ROWS_FARADAY: usize = 1024;
/// Natural logarithms of the temperatures and of the frequencies over the critical one.
const HEATS: [f64; 2] = [-4.7, 9.3];
const FREQUENCIES: [f64; 2] = [-12.0, 24.0];

/// Something that goes wrong when a picture of gas is set up.
#[derive(Debug, thiserror::Error)]
pub enum GasError {
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error("a picture needs at least one pixel to each side")]
    NoPixels,
    #[error("the pipeline was made for another kind of gas")]
    OtherGas,
    #[error("the buffer holds {have} bytes of cells, and the grid needs {need}")]
    FewCells { have: u64, need: u64 },
    #[error(
        "a grid needs at least two cells along each axis, and an outer edge outside of its inner one"
    )]
    BadGrid,
    #[error("snapshots need times that grow, at least one and at most {MAX_SNAPSHOTS}")]
    BadTimes,
}

/// The largest number of snapshots at a time.
pub const MAX_SNAPSHOTS: usize = 64;

/// What to leave out, to be faster. The pipeline is made for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kind {
    pub gas: GasKind,
    /// `Q`, `U` and `V` too, and not only `I`.
    pub polarised: bool,
    /// Rotation and conversion of polarisation on the way.
    pub faraday: bool,
    /// Blobs in the gas.
    pub blobs: bool,
    /// Gas that all of its light sees at the same time, instead of when it left.
    pub frozen: bool,
}

/// Where the gas comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GasKind {
    HotFlow,
    Jet,
    Cells,
}

/// Who looks, and in which direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Eye {
    /// A telescope that is very far away, at the angle `theta` to the axis and `phi` around it.
    /// The shorter side of the picture is `width` wide, in units of the mass of the hole at its
    /// distance.
    Afar {
        theta: f64,
        phi: f64,
        width: f64,
        /// When the light arrives, as `t - r*`.
        time: f64,
    },
    /// Somebody near the hole. The shorter side of the picture shows this angle in radians.
    Near { observer: Observer, field: f64 },
}

/// Gas in a buffer that somebody else fills. See [`cells`](crate::cells) for what is in it.
#[derive(Debug, Clone, Copy)]
pub struct CellSource<'a> {
    pub grid: CellGrid,
    pub plasma: Plasma,
    /// Snapshots one after the other, created with `STORAGE`.
    pub buffer: &'a wgpu::Buffer,
    /// When each snapshot was, the oldest first.
    pub times: &'a [f64],
}

/// Gas for a picture.
#[derive(Debug, Clone, Copy)]
pub enum Source<'a> {
    Formula(Shape),
    Cells(CellSource<'a>),
}

/// What to draw.
#[derive(Debug, Clone, Copy)]
pub struct GasView<'a> {
    pub kerr: Kerr,
    pub eye: Eye,
    pub gas: Source<'a>,
    /// Up to [`MAX_BLOBS`]. More than that are left out.
    pub blobs: &'a [Blob],
    pub radio: Radio,
    /// There is no gas further out than this. At least 20.
    pub reach: f64,
    /// How fine steps are. With 1 light is right to about a part in a thousand.
    pub fineness: f64,
}

/// Pictures of gas as a radio telescope sees it.
pub struct GasTracer {
    kind: Kind,
    size: [u32; 2],
    pipeline: wgpu::ComputePipeline,
    settings: wgpu::Buffer,
    tables: wgpu::Buffer,
    snapshots: wgpu::Buffer,
    light: wgpu::Buffer,
    group: wgpu::BindGroup,
    /// What the table for `θ` was made for.
    squeeze: Option<f64>,
}

/// The longest path in steps.
const MAX_STEPS: u32 = 1200;

impl GasTracer {
    /// What a device has to allow for pictures of this size, and for cells of this many bytes.
    pub fn required_limits(width: u32, height: u32, cells: u64) -> wgpu::Limits {
        let plain = wgpu::Limits::default();
        let most = (u64::from(width) * u64::from(height) * 16).max(cells);
        wgpu::Limits {
            max_storage_buffer_binding_size: plain.max_storage_buffer_binding_size.max(most),
            max_buffer_size: plain.max_buffer_size.max(most),
            ..plain
        }
    }

    /// Set up pictures of `width` by `height` pixels.
    pub fn new(gpu: &GpuContext, width: u32, height: u32, kind: Kind) -> Result<Self, GasError> {
        if width == 0 || height == 0 {
            return Err(GasError::NoPixels);
        }
        gpu.require_limits(&Self::required_limits(width, height, 0))?;
        let pipeline = gpu.compute_pipeline(&source(kind), "radio");
        let settings = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gas-settings"),
            size: size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rows = tables();
        let tables = gpu.storage_buffer("gas-tables", 4 * rows.len() as u32);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.record_write(&mut encoder, &tables, &rows);
        gpu.queue.submit(Some(encoder.finish()));
        let light = gpu.storage_buffer("gas-light", 4 * width * height);
        let group = group(gpu, &pipeline, &settings, &tables, &light);
        Ok(Self {
            kind,
            size: [width, height],
            pipeline,
            settings,
            tables,
            snapshots: gpu.storage_buffer("gas-snapshots", MAX_SNAPSHOTS as u32),
            light,
            group,
            squeeze: None,
        })
    }

    pub fn kind(&self) -> Kind {
        self.kind
    }

    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    /// Change the size of the picture. What is in it is lost.
    pub fn resize(&mut self, gpu: &GpuContext, width: u32, height: u32) -> Result<(), GasError> {
        if width == 0 || height == 0 {
            return Err(GasError::NoPixels);
        }
        if self.size != [width, height] {
            gpu.require_limits(&Self::required_limits(width, height, 0))?;
            self.size = [width, height];
            self.light = gpu.storage_buffer("gas-light", 4 * width * height);
            self.group = group(
                gpu,
                &self.pipeline,
                &self.settings,
                &self.tables,
                &self.light,
            );
        }
        Ok(())
    }

    /// The light in each pixel, row by row from the top: `I`, `Q`, `U` and `V` as four `f32`, in
    /// erg/s/cm²/Hz/sr. North is up and east on the left. Only `I` without polarisation.
    pub fn light(&self) -> &wgpu::Buffer {
        &self.light
    }

    /// Record a picture into [`GasTracer::light`].
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        view: &GasView,
        writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> Result<(), GasError> {
        let kind = match view.gas {
            Source::Formula(Shape::HotFlow(_)) => GasKind::HotFlow,
            Source::Formula(Shape::Jet(_)) => GasKind::Jet,
            Source::Formula(Shape::SoftDisk(_)) => return Err(GasError::OtherGas),
            Source::Cells(_) => GasKind::Cells,
        };
        if kind != self.kind.gas {
            return Err(GasError::OtherGas);
        }
        let mut cells = None;
        if let Source::Cells(source) = &view.gas {
            source.check()?;
            // Times are counted from that of the eye, so that they keep their digits.
            let now = view.eye.time();
            let times: Vec<f32> = source.times.iter().map(|at| (at - now) as f32).collect();
            gpu.record_write(encoder, &self.snapshots, &times);
            if self.squeeze != Some(source.grid.squeeze) {
                gpu.record_write(encoder, &self.tables, &squeeze_rows(&source.grid));
                self.squeeze = Some(source.grid.squeeze);
            }
            cells = Some(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gas-cells"),
                layout: &self.pipeline.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: source.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.snapshots.as_entire_binding(),
                    },
                ],
            }));
        }
        gpu.record_write(encoder, &self.settings, &[self.uniforms(view)]);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gas"),
            timestamp_writes: writes,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        if let Some(cells) = &cells {
            pass.set_bind_group(1, cells, &[]);
        }
        pass.dispatch_workgroups(self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1);
        Ok(())
    }

    fn uniforms(&self, view: &GasView) -> Uniforms {
        let kerr = view.kerr;
        let short = |vector: DVec4| vector.as_vec4().to_array();
        let [width, height] = self.size.map(f64::from);
        let least = width.min(height);
        let mut uniforms = Uniforms::zeroed();
        uniforms.hole = [
            kerr.spin as f32,
            kerr.horizon() as f32,
            kerr.inner_horizon() as f32,
            (1.0 / view.reach.max(20.0)) as f32,
        ];
        let middle = [0.5 * width, 0.5 * height].map(|at| at as f32);
        let pixel = match view.eye {
            Eye::Afar {
                theta, phi, width, ..
            } => {
                let eye = Place::new(0.0, 1.0, theta, phi).direction;
                let (south, east) = compass(eye);
                uniforms.eye = short(eye.extend(0.0));
                uniforms.right = short(east.extend(0.0));
                uniforms.up = short((-south).extend(0.0));
                width / least
            }
            Eye::Near { observer, field } => {
                let place = &observer.place;
                let metric: DMat4 = kerr.metric(place.radius, place.direction.z);
                uniforms.eye = short(place.direction.extend(1.0 / place.radius));
                uniforms.velocity = short(metric * observer.velocity);
                uniforms.right = short(metric * observer.right);
                uniforms.up = short(metric * observer.up);
                uniforms.ahead = short(metric * observer.ahead);
                2.0 * libm::tan(0.5 * field) / least
            }
        };
        // Times are counted from that of the eye.
        uniforms.view = [0.0, pixel as f32, middle[0], middle[1]];

        let Radio { frequency, .. } = view.radio;
        let length = view.radio.length();
        let turns = CHARGE / (TAU * ELECTRON * LIGHT);
        uniforms.light = [
            frequency / (1.5 * turns),
            CHARGE * CHARGE / LIGHT * frequency * length / (2.0 * libm::sqrt(3.0)),
            PLANCK * frequency / (ELECTRON * LIGHT * LIGHT),
            2.0 * PLANCK * frequency * (frequency / LIGHT) * (frequency / LIGHT),
        ]
        .map(|part| part as f32);
        uniforms.turn = [
            CHARGE * CHARGE * turns * length / (ELECTRON * LIGHT * frequency * frequency),
            turns / frequency,
            0.0,
            0.0,
        ]
        .map(|part| part as f32);
        let fineness = view.fineness.max(0.05);
        uniforms.steps = [(0.25 / fineness) as f32, (1.0 / fineness) as f32, 1e-3, 0.0];
        let blobs = &view.blobs[..view.blobs.len().min(MAX_BLOBS)];
        uniforms.size = [self.size[0], self.size[1], MAX_STEPS, blobs.len() as u32];
        let last = r_isco(kerr.spin);
        uniforms.gas = view.gas.numbers(last);
        let now = view.eye.time();
        for (rows, blob) in uniforms.blobs.chunks_mut(2).zip(blobs) {
            let phase = (blob.phase + kerr.turning(blob.radius) * now).rem_euclid(TAU);
            rows[0] = [blob.radius, phase, blob.size, blob.shear].map(|part| part as f32);
            rows[1] = [blob.density, blob.heat, last, now].map(|part| part as f32);
        }
        uniforms
    }
}

impl Eye {
    /// The time at the eye.
    pub fn time(&self) -> f64 {
        match self {
            Self::Afar { time, .. } => *time,
            Self::Near { observer, .. } => observer.place.time,
        }
    }
}

impl CellSource<'_> {
    fn check(&self) -> Result<(), GasError> {
        let CellGrid {
            inner,
            outer,
            counts,
            squeeze,
        } = self.grid;
        let sound = counts.iter().all(|count| *count >= 2)
            && 0.0 < inner
            && inner < outer
            && (0.0..1.0).contains(&squeeze);
        if !sound {
            return Err(GasError::BadGrid);
        }
        let grow = self.times.windows(2).all(|pair| pair[0] < pair[1]);
        if self.times.is_empty() || self.times.len() > MAX_SNAPSHOTS || !grow {
            return Err(GasError::BadTimes);
        }
        let need = (self.times.len() * self.grid.len() * size_of::<crate::cells::Cell>()) as u64;
        if self.buffer.size() < need {
            return Err(GasError::FewCells {
                have: self.buffer.size(),
                need,
            });
        }
        Ok(())
    }
}

impl Source<'_> {
    /// `gas` in the settings.
    fn numbers(&self, last: f64) -> [[f32; 4]; 6] {
        let mut rows = [[0.0; 4]; 6];
        match self {
            Self::Formula(Shape::HotFlow(flow)) => {
                let field = 8.0 * PI * flow.magnetism * PROTON * LIGHT * LIGHT / 6.0;
                rows[0] = [flow.density, flow.heat, flow.height, flow.infall];
                rows[1] = [field, last, 0.0, 0.0];
                rows[2] = [
                    flow.lines.radial,
                    flow.lines.vertical,
                    flow.lines.around,
                    0.0,
                ];
            }
            Self::Formula(Shape::Jet(jet)) => {
                rows[0] = [jet.density, jet.heat, jet.field, jet.opening];
                rows[1] = [jet.thickness, jet.speed, jet.still, 0.0];
            }
            Self::Formula(Shape::SoftDisk(_)) => {}
            Self::Cells(source) => {
                let CellGrid {
                    inner,
                    outer,
                    counts,
                    squeeze,
                } = source.grid;
                let plasma = &source.plasma;
                let gauss = LIGHT * libm::sqrt(4.0 * PI * plasma.density);
                rows[0] = [inner, outer, libm::log(outer / inner), squeeze];
                rows[1] = [
                    plasma.density / PROTON,
                    // Shared evenly between electrons and protons of the same temperature.
                    PROTON / ELECTRON / 3.0,
                    gauss,
                    plasma.most_magnetic,
                ];
                rows[2] = [plasma.ratios[0], plasma.ratios[1], 0.0, 0.0];
                let [radii, thetas, around] = counts.map(f64::from);
                rows[3] = [radii, thetas, around, source.times.len() as f64];
            }
        }
        rows.map(|row| row.map(|part| part as f32))
    }
}

/// The whole shader for one kind of picture.
fn source(kind: Kind) -> String {
    let gas = match kind.gas {
        GasKind::HotFlow => include_str!("shaders/gas_flow.wgsl"),
        GasKind::Jet => include_str!("shaders/gas_jet.wgsl"),
        GasKind::Cells => include_str!("shaders/gas_cells.wgsl"),
    };
    let turns = kind.blobs || kind.gas == GasKind::Cells;
    format!(
        "const TURNS: bool = {turns};\n\
         const POLARISED: bool = {};\n\
         const FARADAY: bool = {};\n\
         const BLOBS: bool = {};\n\
         const FROZEN: bool = {};\n\
         const FIRST_SQUEEZE: u32 = 0u;\n\
         const ROWS_SQUEEZE: u32 = {ROWS_SQUEEZE}u;\n\
         const FIRST_HEAT: u32 = {ROWS_SQUEEZE}u;\n\
         const ROWS_HEAT: u32 = {ROWS_HEAT}u;\n\
         const FIRST_FARADAY: u32 = {}u;\n\
         const ROWS_FARADAY: u32 = {ROWS_FARADAY}u;\n\
         const LOWEST_HEAT: f32 = {:?};\n\
         const RANGE_HEAT: f32 = {:?};\n\
         const LOWEST_X: f32 = {:?};\n\
         const RANGE_X: f32 = {:?};\n\
         {}{}{}{gas}{}",
        kind.polarised,
        kind.polarised && kind.faraday,
        kind.blobs,
        kind.frozen,
        ROWS_SQUEEZE + ROWS_HEAT,
        HEATS[0],
        HEATS[1] - HEATS[0],
        FREQUENCIES[0],
        FREQUENCIES[1] - FREQUENCIES[0],
        include_str!("shaders/settings.wgsl"),
        include_str!("shaders/rays.wgsl"),
        include_str!("shaders/gas_moves.wgsl"),
        include_str!("shaders/radio.wgsl"),
    )
}

/// `y` for even steps of `θ`.
fn squeeze_rows(grid: &CellGrid) -> Vec<[f32; 4]> {
    (0..ROWS_SQUEEZE)
        .map(|row| {
            let theta = PI * row as f64 / (ROWS_SQUEEZE - 1) as f64;
            [grid.y(theta) as f32, 0.0, 0.0, 0.0]
        })
        .collect()
}

/// All rows of `tables` in the shader. Those for cells stay empty until there are any.
fn tables() -> Vec<[f32; 4]> {
    let at = |row: usize, rows: usize, [from, to]: [f64; 2]| {
        libm::exp(from + (to - from) * row as f64 / (rows - 1) as f64)
    };
    let mut rows = vec![[0.0; 4]; ROWS_SQUEEZE];
    rows.extend((0..ROWS_HEAT).map(|row| {
        let heat = at(row, ROWS_HEAT, HEATS);
        let [k0, k1, k2] = bessel(1.0 / heat);
        let hot = Electrons::hot(heat);
        // In the same order as in `Electrons::medium`.
        let less = if hot > 0.0 {
            hot * libm::exp(1.0 / heat)
        } else {
            0.0
        };
        [hot * k0 / k2, less / k2, (1.0 - hot) * k0 / k2, k1 / k2].map(|part| part as f32)
    }));
    rows.extend((0..ROWS_FARADAY).map(|row| {
        let [turn, shift, cool] = faraday(at(row, ROWS_FARADAY, FREQUENCIES));
        [turn as f32, shift as f32, cool as f32, 0.0]
    }));
    rows
}

fn group(
    gpu: &GpuContext,
    pipeline: &wgpu::ComputePipeline,
    settings: &wgpu::Buffer,
    tables: &wgpu::Buffer,
    light: &wgpu::Buffer,
) -> wgpu::BindGroup {
    gpu.bind_group(pipeline, &[(0, settings), (1, tables), (2, light)])
}

/// The brightness of radio light as the temperature of a black body, in kelvin, for long waves.
pub fn brightness_temperature(light: f64, frequency: f64) -> f64 {
    let unit = planck(frequency, 1.0);
    light / unit * ELECTRON * LIGHT * LIGHT / crate::synchrotron::BOLTZMANN
}
