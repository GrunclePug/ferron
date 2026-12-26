//! Follows light through a scene on the GPU.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{CountingSort, GpuContext, GpuError, RANDOM, write_out_loops};
use ferron_view::agx::AgxPresentPass;
use glam::{DVec3, Vec2, Vec3};

use super::clock::{self, Clock, Moment, Timed, Timing};
use super::level::{Level, LevelBuffers, Levels};
use super::live::LiveFilm;
use super::optics::grating::{Grating, Table as OrderTable};
use super::optics::ice::{Ice, IceTable, TABLE_ROWS as ICE_ROWS};
use super::optics::mie::{self, Table as MistTable};
use super::optics::{
    self, FilmMap, Filter, Maps, Mirror, MirrorFill, Mist, Needs, Opening, OpeningPass, Optic,
    PLACES, SkyPolar, Speckle, Spread, StressMap,
};
use super::scene::{Eye, Gas, Haze, Lamp, MOST_THINGS, Matter, Scene, SceneError, Sky, Toward};
use super::shape::{Piece, Shape};
use super::slow::SlowFilm;
use super::spectrum::{Spectrum, develop};
use super::waves::{Balance, Waves};
use super::{drops, rough};

/// Most rows that the shapes of a scene take: one for each plane of a [`Shape::Cut`] and each
/// wave, and two for each piece of a [`Shape::Turned`].
pub const MOST_ROWS: usize = 4096;
/// Places on each path from a lamp that paths from the eye can find.
const SLOTS: u32 = 6;
/// Cells of the grid that finds places close to each other.
const CELLS: u32 = 1 << 18;
/// First row of the table of rough surfaces, then of the shapes.
const ROUGH: usize = 2 * drops::ROWS;
const SHAPES: usize = ROUGH + rough::ROWS * rough::ROWS;
/// First row of what optics are made of: for the film, then for the [`super::Guides`].
const OPTICS: usize = SHAPES + MOST_ROWS;
/// Rows of each of the two.
const OPTIC_ROWS: usize = 16_384;
const _: () = assert!(optics::HEAD + MOST_THINGS * optics::MOST_OPTIC_ROWS <= OPTIC_ROWS);
/// First row of the maps of films, and then those of stress.
const MAPS: usize = OPTICS + 2 * OPTIC_ROWS;
/// The surfaces that the shader takes for smooth, `SMOOTH` there.
pub const SMOOTH: f32 = 0.06;
/// Metal below this roughness makes patterns that are sharp enough to aim at it.
pub(super) const GUIDED: f32 = 0.35;

/// Radius of the spot in which paths meet if a picture has a single pass, in pixels, and at least as
/// a part of the radius that the settings say.
const SPOT: f32 = 0.5;
const SMALLEST_SPOT: f32 = 0.1;

/// `struct Settings` in `shaders/volume_scene.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct SettingsRow {
    eye: Vec3,
    solids: u32,
    ahead: Vec3,
    width: u32,
    right: Vec3,
    height: u32,
    up: Vec3,
    pass_number: u32,
    to_x: [f32; 4],
    to_y: [f32; 4],
    to_z: [f32; 4],
    seed: u32,
    things: u32,
    lamps: u32,
    bounces: u32,
    paths: u32,
    slots: u32,
    cells: u32,
    farthest: f32,
    radius: f32,
    aim_lamp: f32,
    aim_eye: f32,
    connect: f32,
    merge: f32,
    merge_all: u32,
    targets: u32,
    first: u32,
    fog_absorb: [f32; 4],
    fog_scatter: f32,
    fog_lean: f32,
    sky_kind: u32,
    drops: u32,
    sky_low: [f32; 4],
    sky_high: [f32; 4],
    mass: [f32; 4],
    middle: Vec3,
    rough: u32,
    shift: Vec3,
    split: f32,
    jitter: [f32; 2],
    jittered: u32,
    aim_gas: u32,
    stray: f32,
    levels: u32,
    pad: [u32; 2],
    red: [f32; 4],
    blue: [f32; 4],
}

impl SettingsRow {
    /// The same for a film with more or fewer pixels.
    pub(super) fn with_size(self, [width, height]: [u32; 2], jitter: Option<[f32; 2]>) -> Self {
        Self {
            width,
            height,
            jitter: jitter.unwrap_or_default(),
            jittered: u32::from(jitter.is_some()),
            ..self
        }
    }
}

/// `struct Thing` in `shaders/volume_scene.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ThingRow {
    turn: [f32; 4],
    place: Vec3,
    reach: f32,
    size: [f32; 4],
    shape: u32,
    first: u32,
    count: u32,
    matter: u32,
    colour: [f32; 4],
    other: [f32; 4],
    index: [f32; 4],
    absorb: [f32; 4],
    scatter: f32,
    lean: f32,
    roughness: f32,
    squares: f32,
    lamp: u32,
    cells: [u32; 3],
}

/// `struct Lamp` in `shaders/volume_scene.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LampRow {
    glow: [f32; 4],
    facing: Vec3,
    thing: u32,
    area: f32,
    cone: f32,
    start: f32,
    aim: f32,
    flow: f32,
    solids: u32,
    disc: f32,
    guided: f32,
}

/// `struct Scene` in `shaders/volume_scene.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct SceneRows {
    things: [ThingRow; super::scene::MOST_THINGS],
    lamps: [LampRow; super::scene::MOST_LAMPS],
    targets: [u32; super::scene::MOST_THINGS],
}

/// `struct Show` in `shaders/volume_show.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShowRow {
    to_rgb: [[f32; 4]; 3],
    size: [f32; 2],
    passes: f32,
    paths: f32,
    chosen: u32,
    /// Part of the film in a clear picture, or of the light if that is a moment in slow motion.
    share: f32,
    /// Patterns of grains that lie on each other, or 0 if the light isn't that of a laser.
    patterns: u32,
    strength: f32,
    /// X, Y and Z of white light.
    white: Vec3,
    slow: u32,
    across: Vec3,
    pad_across: u32,
    along: Vec3,
    pad_along: u32,
    edge: [f32; 2],
    pad_edge: [u32; 2],
    places: [[f32; 4]; PLACES],
}

// Layouts must match the WGSL structs byte for byte.
const _: () = {
    assert!(size_of::<SettingsRow>() == 352);
    assert!(std::mem::offset_of!(SettingsRow, seed) == 112);
    assert!(std::mem::offset_of!(SettingsRow, fog_absorb) == 176);
    assert!(std::mem::offset_of!(SettingsRow, middle) == 256);
    assert!(std::mem::offset_of!(SettingsRow, red) == 320);
    assert!(size_of::<ThingRow>() == 160);
    assert!(std::mem::offset_of!(ThingRow, colour) == 64);
    assert!(size_of::<LampRow>() == 64);
    assert!(size_of::<SceneRows>() == 48 * 160 + 16 * 64 + 48 * 4);
    assert!(size_of::<ShowRow>() == 144 + 16 * PLACES);
    assert!(std::mem::offset_of!(ShowRow, white) == 80);
    assert!(std::mem::offset_of!(ShowRow, places) == 144);
};

/// How paths of light are made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Paths from the eye only, which hit a lamp by chance, or also aim at one from each place
    /// where they stop. This is simple and never wrong on average, so it is what the others are
    /// checked against. Bright patterns behind glass take it very long.
    Plain {
        /// Whether to aim at lamps, and at gas that glows.
        aim: bool,
    },
    /// Paths from the lamps and from the eye.
    Joined(Joints),
}

/// Ways to join paths from lamps and paths from the eye.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Joints {
    /// Aim at the eye from each place where a path from a lamp stops.
    pub aim_eye: bool,
    /// Join two places by a straight line.
    pub connect: bool,
    /// Join paths where both stop at about the same place. This finds bright patterns that are
    /// seen through glass or in a mirror.
    pub merge: bool,
}

impl Default for Method {
    fn default() -> Self {
        Self::Joined(Joints {
            aim_eye: true,
            connect: true,
            merge: true,
        })
    }
}

/// What can be changed while light gathers. Any change starts the picture over.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraceSettings {
    /// How paths are made.
    pub method: Method,
    /// Most straight pieces from a lamp to the eye.
    pub bounces: u32,
    /// Start of the random numbers.
    pub seed: u32,
    /// Distance in metres at which two paths count as meeting, in the first pass. It shrinks
    /// from pass to pass, so that the blur goes away.
    pub radius: f32,
}

impl Default for TraceSettings {
    fn default() -> Self {
        Self {
            method: Method::default(),
            bounces: 16,
            seed: 0,
            radius: 0.01,
        }
    }
}

/// How the film becomes a picture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Look {
    /// Brightness, as a factor.
    pub exposure: f32,
    /// Temperature in kelvin of the light that looks white, or none for light that is equally
    /// strong at all wavelengths.
    pub white: Option<f32>,
    /// Thing to draw an outline around.
    pub chosen: Option<usize>,
}

impl Look {
    /// The light that looks white.
    pub fn white(&self) -> Spectrum {
        self.white.map_or(Spectrum([1.0; 32]), |kelvin| {
            Spectrum::glow(f64::from(kelvin))
        })
    }
}

impl Default for Look {
    fn default() -> Self {
        Self {
            exposure: 1.0,
            white: None,
            chosen: None,
        }
    }
}

/// Why light can't be followed.
#[derive(Debug, thiserror::Error)]
pub enum TraceError {
    /// The scene can't be drawn.
    #[error(transparent)]
    Scene(#[from] SceneError),
    /// The GPU can't do it.
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// Where in a pass the tracer is. Paths and tiles are counted in groups of 64.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    Start,
    Lamps(u32),
    Sort,
    Eye(u32),
}

/// What [`Tracer::encode_slice`] recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slice {
    /// Whether the paths start at the eye, not at the lamps.
    pub from_eye: bool,
    /// Number of paths, or 0 for the part that sorts where they stopped.
    pub paths: u32,
    /// Whether this was the end of a pass.
    pub whole: bool,
}

/// Follows light through a scene and gathers it on a film, pass by pass. The longer it runs, the
/// closer the film comes to the right picture.
pub struct Tracer {
    width: u32,
    height: u32,
    paths: u32,
    passes: u32,
    /// Passes of the pictures before, see [`Tracer::next_frame`].
    earlier: u32,
    jitter: Option<[f32; 2]>,
    /// Makes each pass show the right colours in the light that is white in this.
    balance: Option<Balance>,
    next: Step,
    settings: TraceSettings,
    eye: Eye,
    scene: Prepared,
    filter: Option<Filter>,
    /// The opening of the camera, and what lets light go through it.
    opening: Option<Opening>,
    /// The only wavelength of all light in nanometres.
    laser: Option<f32>,
    spread: Option<Spread>,
    /// Whether paths carry their polarisation even if nothing needs it.
    polar: bool,
    films: Vec<FilmMap>,
    films_changed: bool,
    stresses: Vec<StressMap>,
    stresses_changed: bool,
    /// Of the gratings in the scene.
    orders: Vec<(Grating, OrderTable)>,
    orders_changed: bool,
    /// Of the clouds in the scene.
    mists: Vec<(Mist, MistTable)>,
    /// Of the ice in the scene.
    ices: Vec<IceTable>,
    /// Of rough surfaces with a film of changing thickness, and what fills them.
    mirrors: Vec<Mirror>,
    mirror_fill: Option<MirrorFill>,
    tables_changed: bool,
    /// Whether places for marks beyond those of `paths` may hold old ones.
    old_marks: bool,
    buffers: Buffers,
    kernels: Kernels,
    show: Show,
}

struct Kernel {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
}

/// What the shaders of a [`Tracer`] know about numbers on grids. All scenes take longer with more of
/// it, even those that don't need it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Grids {
    /// Nothing.
    #[default]
    None,
    /// [`Shape::Level`].
    Surfaces,
    /// That and [`Matter::Stained`].
    Stains,
}

impl Grids {
    /// The first line of the shaders that contain `shaders/volume_scene.wgsl`.
    pub(super) fn first_line(self) -> &'static str {
        match self {
            Self::None => "const LEVELS = false; const STAINED = false;\n",
            Self::Surfaces => "const LEVELS = true; const STAINED = false;\n",
            Self::Stains => "const LEVELS = true; const STAINED = true;\n",
        }
    }

    /// `stain`, which `shaders/volume_matter.wgsl` needs. Drivers make slower shaders of it even if
    /// nothing uses it.
    pub(super) fn stain(self) -> &'static str {
        match self {
            Self::None | Self::Surfaces => {
                "fn stain(thing: u32, place: vec3<f32>, along: vec3<f32>, length: f32) -> Light {\n\
                 return Light(0.0);\n}\n"
            }
            Self::Stains => include_str!("../shaders/volume_stain.wgsl"),
        }
    }
}

/// The kernels that follow light, and those that prepare the marks.
struct Kernels {
    grids: Grids,
    needs: Needs,
    light: Kernel,
    count_crowds: Kernel,
    thin_crowds: Kernel,
    eyes: Kernel,
    reference: Kernel,
    /// Rows, slices, and all of the gas.
    sums: [Kernel; 3],
}

/// What the shaders do about time.
fn clock_source(timing: Timing) -> String {
    let clock = include_str!("../shaders/volume_clock.wgsl");
    match timing {
        Timing::None => include_str!("../shaders/volume_no_clock.wgsl").to_owned(),
        Timing::Moment => [clock, include_str!("../shaders/volume_gate.wgsl")].concat(),
        Timing::Slices(_) => [clock, include_str!("../shaders/volume_slices.wgsl")].concat(),
    }
}

impl Kernels {
    fn new(gpu: &GpuContext, buffers: &Buffers, grids: Grids, needs: Needs) -> Self {
        let scene = [
            grids.first_line(),
            &needs.first_lines(OPTICS),
            include_str!("../shaders/volume_scene.wgsl"),
        ];
        let scene = &*scene.concat();
        let sums = [scene, include_str!("../shaders/volume_sums.wgsl")].concat();
        let matter = include_str!("../shaders/volume_matter.wgsl");
        let timing = buffers.timed.as_ref().map_or(Timing::None, |t| t.timing);
        let shared = [
            scene,
            RANDOM,
            matter,
            grids.stain(),
            &needs.shader(),
            &clock_source(timing),
        ]
        .concat();
        let joined = [&shared, include_str!("../shaders/volume_marks.wgsl")].concat();
        let light = [
            &joined,
            needs.light_shader(),
            include_str!("../shaders/volume_light.wgsl"),
        ]
        .concat();
        let thin = [&joined, include_str!("../shaders/volume_thin.wgsl")].concat();
        let eyes = [
            &joined,
            needs.eye_shader(),
            needs.keep_shader(),
            include_str!("../shaders/volume_eye.wgsl"),
        ]
        .concat();
        let reference = [
            &shared,
            needs.keep_shader(),
            include_str!("../shaders/volume_reference.wgsl"),
        ]
        .concat();
        let kernel = |source: &str, entry: &str, bound: &[(u32, &wgpu::Buffer)]| {
            let pipeline = gpu.compute_pipeline(&write_out_loops(source), entry);
            let group = gpu.bind_group(&pipeline, bound);
            Kernel { pipeline, group }
        };
        // The large ones take a driver seconds to compile, so do them side by side.
        std::thread::scope(|scope| {
            let light = scope.spawn(|| kernel(&light, "light_paths", &buffers.for_light()));
            let eyes = scope.spawn(|| kernel(&eyes, "eye_paths", &buffers.for_eyes()));
            Self {
                grids,
                needs,
                reference: kernel(&reference, "reference", &buffers.for_reference()),
                count_crowds: kernel(&thin, "count_crowds", &buffers.for_counting()),
                thin_crowds: kernel(&thin, "thin_crowds", &buffers.for_thinning()),
                sums: [
                    kernel(&sums, "sum_rows", &buffers.for_rows()),
                    kernel(&sums, "sum_slices", &buffers.for_slices()),
                    kernel(&sums, "sum_all", &buffers.for_slices()),
                ],
                light: light.join().expect("a shader that compiles"),
                eyes: eyes.join().expect("a shader that compiles"),
            }
        })
    }

    /// Use other buffers.
    fn bind(&mut self, gpu: &GpuContext, buffers: &Buffers) {
        let bind = |kernel: &mut Kernel, bound: &[(u32, &wgpu::Buffer)]| {
            kernel.group = gpu.bind_group(&kernel.pipeline, bound);
        };
        bind(&mut self.light, &buffers.for_light());
        bind(&mut self.count_crowds, &buffers.for_counting());
        bind(&mut self.thin_crowds, &buffers.for_thinning());
        bind(&mut self.eyes, &buffers.for_eyes());
        bind(&mut self.reference, &buffers.for_reference());
        let [rows, slices, all] = &mut self.sums;
        bind(rows, &buffers.for_rows());
        bind(slices, &buffers.for_slices());
        bind(all, &buffers.for_slices());
    }
}

struct Buffers {
    settings: wgpu::Buffer,
    scene: wgpu::Buffer,
    tables: wgpu::Buffer,
    /// Rows that fit in it.
    table_rows: usize,
    crowds: wgpu::Buffer,
    /// The cells of gas, which belong to the caller. One empty cell until there are some.
    gas: wgpu::Buffer,
    /// Where the light of the gas comes from, and how many pairs of numbers fit.
    gas_sums: (wgpu::Buffer, u32),
    levels: Levels,
    /// Pixels that fit in the next two.
    pixels: u32,
    /// Whether there is room for the light of a pass behind the film.
    keeps: bool,
    film: wgpu::Buffer,
    splats: wgpu::Buffer,
    /// Paths from lamps that fit in the next two.
    paths: u32,
    /// Whether there is room for the polarisation at each mark.
    polar: bool,
    marks: wgpu::Buffer,
    sort: CountingSort,
    timed: Option<Timed>,
}

impl Buffers {
    fn new(gpu: &GpuContext, pixels: u32, paths: u32, timing: Timing) -> Self {
        let words = |label, count: usize| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: count as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let [film, splats] = Self::film(gpu, pixels, false);
        let (marks, sort) = Self::marks(gpu, paths, false);
        Self {
            settings: words("volume-settings", size_of::<SettingsRow>()),
            scene: words("volume-scene", size_of::<SceneRows>()),
            tables: Self::tables(gpu, MAPS),
            table_rows: MAPS,
            crowds: gpu.storage_buffer("volume-crowds", CELLS),
            gas: gpu.storage_buffer("volume-no-gas", 4),
            gas_sums: Self::gas_sums(gpu, 1),
            levels: Levels::new(gpu),
            pixels,
            keeps: false,
            film,
            splats,
            paths,
            polar: false,
            marks,
            sort,
            timed: Timed::new(gpu, timing, pixels, paths * SLOTS),
        }
    }

    fn tables(gpu: &GpuContext, rows: usize) -> wgpu::Buffer {
        gpu.storage_buffer("volume-tables", 4 * rows as u32)
    }

    fn gas_sums(gpu: &GpuContext, pairs: u32) -> (wgpu::Buffer, u32) {
        (gpu.storage_buffer("volume-gas-sums", 2 * pairs), pairs)
    }

    fn film(gpu: &GpuContext, pixels: u32, keeps: bool) -> [wgpu::Buffer; 2] {
        // The light of two pixels takes the room of one.
        let kept = if keeps { pixels.div_ceil(2) } else { 0 };
        [
            gpu.storage_buffer("volume-film", 4 * (pixels + kept)),
            gpu.storage_buffer("volume-splats", 6 * pixels),
        ]
    }

    fn marks(gpu: &GpuContext, paths: u32, polar: bool) -> (wgpu::Buffer, CountingSort) {
        let slots = paths * SLOTS;
        (
            gpu.storage_buffer(
                "volume-marks",
                (slots + polar_marks(slots, polar)) * MARK_WORDS,
            ),
            CountingSort::new(gpu, slots, CELLS + 2 * slots.div_ceil(64)),
        )
    }

    /// The clock, and the ways to the marks if a shader uses those.
    fn for_clock(&self, marks: bool) -> Vec<(u32, &wgpu::Buffer)> {
        let Some(timed) = &self.timed else {
            return Vec::new();
        };
        let ways = marks.then_some((14, &timed.ways));
        let slices = (15..).zip(timed.slices.iter().flatten());
        [(13, &timed.row)]
            .into_iter()
            .chain(ways)
            .chain(slices)
            .collect()
    }

    fn for_light(&self) -> Vec<(u32, &wgpu::Buffer)> {
        let bound = [
            (0, &self.settings),
            (1, &self.scene),
            (2, &self.tables),
            (3, &self.marks),
            (4, self.sort.keys()),
            (5, &self.splats),
            (7, &self.gas),
            (12, self.levels.numbers()),
        ];
        [&bound[..], &self.for_clock(true)].concat()
    }

    fn for_counting(&self) -> [(u32, &wgpu::Buffer); 3] {
        [
            (0, &self.settings),
            (4, self.sort.keys()),
            (5, &self.crowds),
        ]
    }

    fn for_thinning(&self) -> [(u32, &wgpu::Buffer); 4] {
        [
            (0, &self.settings),
            (3, &self.marks),
            (4, self.sort.keys()),
            (5, &self.crowds),
        ]
    }

    fn for_rows(&self) -> [(u32, &wgpu::Buffer); 4] {
        [
            (0, &self.settings),
            (1, &self.scene),
            (3, &self.gas_sums.0),
            (7, &self.gas),
        ]
    }

    fn for_slices(&self) -> [(u32, &wgpu::Buffer); 3] {
        [(0, &self.settings), (1, &self.scene), (3, &self.gas_sums.0)]
    }

    fn for_eyes(&self) -> Vec<(u32, &wgpu::Buffer)> {
        let bound = [
            (0, &self.settings),
            (1, &self.scene),
            (2, &self.tables),
            (3, &self.marks),
            (4, self.sort.starts()),
            (5, self.sort.order()),
            (6, &self.film),
            (7, &self.gas),
            (8, &self.gas_sums.0),
            (12, self.levels.numbers()),
        ];
        [&bound[..], &self.for_clock(true)].concat()
    }

    fn for_reference(&self) -> Vec<(u32, &wgpu::Buffer)> {
        let bound = [
            (0, &self.settings),
            (1, &self.scene),
            (2, &self.tables),
            (3, &self.film),
            (7, &self.gas),
            (8, &self.gas_sums.0),
            (12, self.levels.numbers()),
        ];
        [&bound[..], &self.for_clock(false)].concat()
    }
}

struct Show {
    pipeline: wgpu::RenderPipeline,
    group: wgpu::BindGroup,
    settings: wgpu::Buffer,
}

/// Bytes of a `Mark` in `shaders/volume_marks.wgsl`.
const MARK_WORDS: u32 = 12;

/// The room of so many marks holds the polarisation at all marks, if there is one.
fn polar_marks(slots: u32, polar: bool) -> u32 {
    if polar { slots.div_ceil(2) } else { 0 }
}

/// Limits that a device needs for a film of this size, with this many paths from lamps in a pass.
pub fn required_limits(width: u32, height: u32, paths: u32) -> wgpu::Limits {
    limits_with(width, height, paths, Timing::None)
}

pub(super) fn limits_with(width: u32, height: u32, paths: u32, timing: Timing) -> wgpu::Limits {
    let defaults = wgpu::Limits::default();
    let slots = u64::from(paths) * u64::from(SLOTS);
    // Scenes that need the polarisation of light have half as much again.
    let marks = (slots + slots.div_ceil(2)) * u64::from(MARK_WORDS) * 4;
    // The splats are the largest per pixel, with 6 words.
    let film = u64::from(width) * u64::from(height) * 24;
    let largest = marks.max(film);
    wgpu::Limits {
        max_storage_buffer_binding_size: defaults.max_storage_buffer_binding_size.max(largest),
        max_buffer_size: defaults.max_buffer_size.max(largest),
        ..defaults
    }
    .or_better_values_from(&clock::required_limits(
        timing,
        u64::from(width) * u64::from(height),
        u64::from(paths) * u64::from(SLOTS),
    ))
}

impl Tracer {
    /// Prepare a film of a size, for passes with `paths` paths from the lamps. More paths make
    /// each pass better and slower. About one for every three pixels is a good start.
    ///
    /// # Errors
    ///
    /// If the device has lower limits than [`required_limits`].
    pub fn new(gpu: &GpuContext, width: u32, height: u32, paths: u32) -> Result<Self, GpuError> {
        Self::with_grids(gpu, [width, height], paths, Grids::None)
    }

    /// The same for scenes with something on a grid. The first call to [`Tracer::set_levels`] in a
    /// scene that needs more than this gives it more, but then the shaders have to be compiled
    /// again, which can take a second or more.
    ///
    /// # Errors
    ///
    /// The same as for [`Tracer::new`].
    pub fn with_grids(
        gpu: &GpuContext,
        size: [u32; 2],
        paths: u32,
        grids: Grids,
    ) -> Result<Self, GpuError> {
        Self::with_clock(gpu, size, paths, grids, Timing::None)
    }

    pub(super) fn with_clock(
        gpu: &GpuContext,
        [width, height]: [u32; 2],
        paths: u32,
        grids: Grids,
        timing: Timing,
    ) -> Result<Self, GpuError> {
        gpu.require_limits(&limits_with(width, height, paths, timing))?;
        let (width, height) = (width.max(1), height.max(1));
        let paths = paths.max(1);
        let buffers = Buffers::new(gpu, width * height, paths, timing);
        let kernels = Kernels::new(gpu, &buffers, grids, Needs::default());
        let show = Show::new(gpu, &buffers);
        Ok(Self {
            width,
            height,
            paths,
            passes: 0,
            earlier: 0,
            jitter: None,
            balance: None,
            next: Step::Start,
            settings: TraceSettings::default(),
            eye: Eye::looking(Vec3::Z, Vec3::ZERO, 1.0),
            scene: Prepared::new(&Scene::default()),
            filter: None,
            opening: None,
            laser: None,
            spread: None,
            polar: false,
            films: Vec::new(),
            films_changed: false,
            stresses: Vec::new(),
            stresses_changed: false,
            orders: Vec::new(),
            orders_changed: false,
            mists: Vec::new(),
            ices: Vec::new(),
            mirrors: Vec::new(),
            mirror_fill: None,
            tables_changed: true,
            old_marks: false,
            buffers,
            kernels,
            show,
        })
    }

    /// Change the size of the film and the number of paths from lamps. The picture starts over
    /// if this changes anything. Going back to a smaller size and up again costs nothing, so a
    /// program can use a small film while things move.
    ///
    /// # Errors
    ///
    /// If the device has lower limits than [`required_limits`].
    pub fn resize(
        &mut self,
        gpu: &GpuContext,
        width: u32,
        height: u32,
        paths: u32,
    ) -> Result<(), GpuError> {
        let (width, height, paths) = (width.max(1), height.max(1), paths.max(1));
        if (width, height, paths) == (self.width, self.height, self.paths) {
            return Ok(());
        }
        gpu.require_limits(&limits_with(width, height, paths, self.timing()))?;
        let buffers = &mut self.buffers;
        let more_pixels = width * height > buffers.pixels;
        if more_pixels {
            buffers.pixels = width * height;
            [buffers.film, buffers.splats] = Buffers::film(gpu, buffers.pixels, buffers.keeps);
            if let Some(timed) = &mut buffers.timed {
                timed.slices = Timed::slices(gpu, timed.timing, buffers.pixels);
            }
            self.show.bind(gpu, buffers);
        }
        let more_paths = paths > buffers.paths;
        if more_paths {
            buffers.paths = paths;
            (buffers.marks, buffers.sort) = Buffers::marks(gpu, paths, buffers.polar);
            if let Some(timed) = &mut buffers.timed {
                timed.ways = Timed::ways(gpu, paths * SLOTS);
            }
        }
        if more_pixels || more_paths {
            self.kernels.bind(gpu, buffers);
        }
        self.old_marks = paths < buffers.paths;
        (self.width, self.height, self.paths) = (width, height, paths);
        self.restart();
        Ok(())
    }

    /// Look at another scene. The picture starts over.
    ///
    /// # Errors
    ///
    /// If the scene doesn't pass [`Scene::check`] or its shapes take too much room.
    pub fn set_scene(&mut self, scene: &Scene) -> Result<(), SceneError> {
        scene.check()?;
        let prepared = Prepared::new(scene);
        if self.buffers.timed.is_some() && prepared.glowing().is_some() {
            return Err(SceneError::GlowNeverFlashes);
        }
        if prepared.shapes.len() > MOST_ROWS {
            return Err(SceneError::TooManyRows(prepared.shapes.len()));
        }
        self.scene = prepared;
        self.find_orders();
        self.find_mists();
        self.find_mirrors();
        self.buffers.levels.clear();
        self.tables_changed = true;
        self.restart();
        Ok(())
    }

    /// Set the numbers for each [`Shape::Level`] of the scene, in the order of its things. Those
    /// without numbers are empty, as all of them are after [`Tracer::set_scene`]. The picture starts
    /// over.
    ///
    /// The next pass copies the numbers, so the buffers can change after it has been recorded. Call
    /// this again to follow the change.
    ///
    /// # Errors
    ///
    /// If the numbers take more room than the device allows in one buffer.
    pub fn set_levels(
        &mut self,
        gpu: &GpuContext,
        levels: &[LevelBuffers<'_>],
    ) -> Result<(), GpuError> {
        let mut shapes: Vec<(usize, usize, Level)> = (self.scene.order.iter().enumerate())
            .filter_map(|(row, index)| match self.scene.things[row].source.shape {
                Shape::Level(level) => Some((*index, row, level)),
                _ => None,
            })
            .collect();
        shapes.sort_by_key(|(index, ..)| *index);
        let old = self.buffers.levels.numbers().clone();
        let both: Vec<_> = (shapes.iter().zip(levels))
            .map(|((_, _, level), buffers)| (*level, *buffers))
            .collect();
        let places = self.buffers.levels.place(gpu, &both)?;
        for (_, row, _) in &shapes {
            self.scene.things[*row].row.count = 0;
        }
        for (((_, row, _), place), buffers) in shapes.iter().zip(places).zip(levels) {
            let row = &mut self.scene.things[*row].row;
            row.first = place.first;
            row.count = place.nodes;
            row.cells = [0, place.colours, place.velocities];
            row.size[3] = buffers.velocities.map_or(0.0, |(_, seconds)| seconds);
        }
        let stained = |thing: &PreparedThing| matches!(thing.source.matter, Matter::Stained { .. });
        let needed = if both.is_empty() {
            Grids::None
        } else if self.scene.things.iter().any(stained) {
            Grids::Stains
        } else {
            Grids::Surfaces
        };
        if self.kernels.grids < needed {
            self.kernels = Kernels::new(gpu, &self.buffers, needed, self.kernels.needs);
        } else if old != *self.buffers.levels.numbers() {
            self.kernels.bind(gpu, &self.buffers);
        }
        self.restart();
        Ok(())
    }

    /// Set what is in the cells of [`super::scene::Matter::Gas`]: one `vec4<f32>` for each cell, the
    /// cells along x first. `x` is how much smoke there is, and `y` how much hotter it is than
    /// the air around it, as a multiple of the 293 K of that air: `kelvin = 293 (1 + y)`. The
    /// others aren't used.
    ///
    /// The buffer needs [`wgpu::BufferUsages::STORAGE`], and stays the caller's. After changing
    /// what is in it, call [`Tracer::restart`]. Cells after its end count as its last one or as
    /// empty.
    pub fn set_gas(&mut self, gpu: &GpuContext, cells: &wgpu::Buffer) {
        if self.buffers.gas != *cells {
            self.buffers.gas = cells.clone();
            self.kernels.bind(gpu, &self.buffers);
        }
        self.restart();
    }

    /// Look from somewhere else. The picture starts over if this changes anything.
    pub fn set_eye(&mut self, eye: Eye) {
        if self.eye != eye {
            self.eye = eye;
            self.restart();
        }
    }

    /// Put a filter in front of the camera, or take it away. The picture starts over if this changes
    /// anything.
    ///
    /// The first pass with a filter or with an [`super::optics::Optic`] in the scene has to compile
    /// other shaders, which can take a second or more. So does the first one without.
    pub fn set_filter(&mut self, filter: Option<Filter>) {
        if self.filter != filter {
            self.filter = filter;
            self.restart();
        }
    }

    /// Let light spread at the opening of the camera, so that small bright lights become stars, or don't.
    /// The picture starts over if this changes anything. The first pass with an opening has to compile
    /// other shaders, as with a filter.
    ///
    /// Light of paths from the lamps that aim at the eye doesn't spread. It comes from things that aren't
    /// smooth, and those are hardly ever bright enough for a star. If the opening is so small that it blurs
    /// the whole picture by more than a pixel, such paths don't aim at the eye. The other ways to join paths
    /// find the same light then, with more noise.
    pub fn set_opening(&mut self, opening: Option<Opening>) {
        if self.opening != opening {
            self.opening = opening;
            self.restart();
        }
    }

    /// Let all light come from a laser with this wavelength in nanometres instead, as bright as it was,
    /// or don't. The picture starts over if this changes anything.
    ///
    /// Behind an opening ([`Tracer::set_opening`]), a picture of such light has grains when it is shown.
    /// [`Tracer::read`] returns the light without them. Behind a filter there is one pattern of grains, and
    /// without one there are two that lie on each other.
    pub fn set_laser(&mut self, laser: Option<f32>) {
        if self.laser != laser {
            self.laser = laser;
            self.restart();
        }
    }

    /// Let paths carry the polarisation of their light even if nothing in the scene needs that. Light
    /// that glass and metal have reflected before is brighter or darker with it after they reflect it
    /// again, as in nature. Otherwise they treat all light as if it weren't polarised. The picture
    /// starts over if this changes anything.
    pub fn set_polarised(&mut self, polar: bool) {
        if self.polar != polar {
            self.polar = polar;
            self.restart();
        }
    }

    /// Set how thick the films of the scene are at each place, for each [`FilmMap`] that they name. The
    /// picture starts over.
    ///
    /// Maps that name more or fewer numbers than their size count as if their last ones were 0.
    pub fn set_films(&mut self, films: &[FilmMap]) {
        // The maps of stress follow those of the films, and move if there is more or less of these.
        let size = |films: &[FilmMap]| films.iter().map(FilmMap::rows).sum::<usize>();
        let moved = size(&self.films) != size(films);
        self.stresses_changed |= moved;
        self.orders_changed |= moved;
        self.films.resize(films.len(), FilmMap::default());
        for (own, film) in self.films.iter_mut().zip(films) {
            own.clone_from(film);
        }
        self.films_changed = true;
        self.find_mirrors();
        self.restart();
    }

    /// Set the stress in plates that name a [`StressMap`]. The picture starts over.
    pub fn set_stresses(&mut self, stresses: &[StressMap]) {
        // The tables of gratings follow these.
        self.orders_changed = true;
        self.stresses = stresses.to_vec();
        self.stresses_changed = true;
        self.restart();
    }

    /// Whether these are the eye and the settings of the picture so far.
    pub fn shows(&self, eye: Eye, settings: TraceSettings) -> bool {
        self.eye == eye && self.settings == settings
    }

    /// Change how light is followed. The picture starts over if this changes anything.
    pub fn set_settings(&mut self, settings: TraceSettings) {
        if self.settings != settings {
            self.settings = settings;
            self.restart();
        }
    }

    /// What the shaders do about time.
    fn timing(&self) -> Timing {
        self.buffers
            .timed
            .as_ref()
            .map_or(Timing::None, |t| t.timing)
    }

    /// Cut time in another way. The picture starts over if this changes anything. Without a clock,
    /// nothing happens.
    pub(super) fn set_clock(&mut self, clock: Clock) {
        if let Some(timed) = &mut self.buffers.timed
            && timed.clock != clock
        {
            timed.clock = clock;
            self.restart();
        }
    }

    /// The same for the only moment that counts.
    pub(super) fn set_moment(&mut self, moment: Moment) {
        if let Some(timed) = &mut self.buffers.timed
            && timed.moment != moment
        {
            timed.moment = moment;
            self.restart();
        }
    }

    /// What it has for its clock.
    pub(super) fn timed(&self) -> Option<&Timed> {
        self.buffers.timed.as_ref()
    }

    /// Start the picture over.
    pub fn restart(&mut self) {
        self.passes = 0;
        self.earlier = 0;
        self.next = Step::Start;
    }

    /// Start the next picture of a film that moves: forget the light, but go on with other random
    /// numbers and wavelengths. After one more pass, the picture holds the light of that pass
    /// only, as a denoiser wants it (see [`super::Guides`]).
    ///
    /// Call this after changing the scene, the eye or the settings, because those start over from
    /// the first random numbers. `frame` counts the pictures.
    pub fn next_frame(&mut self, frame: u32) {
        self.restart();
        self.earlier = frame;
    }

    /// Make each pass show the right colours in light that is this white, or only all of them
    /// together. The picture starts over.
    pub(super) fn set_white(&mut self, white: Option<Spectrum>) {
        self.balance = white.map(Balance::new);
        self.restart();
    }

    /// The wavelengths of this pass.
    fn waves(&self) -> Waves {
        let number = self.number();
        if let Some(length) = self.laser {
            return Waves::of_laser(length.into());
        }
        match &self.balance {
            None => Waves::of_pass(number),
            Some(balance) => {
                let lamps = self.scene.lamps.iter().map(|lamp| &lamp.glow);
                Waves::balanced(number, balance, lamps)
            }
        }
    }

    /// Let all paths from the eye go through the same place in their pixel, from `[0, 0]` at its
    /// upper left to `[1, 1]`, instead of a random one each. Upscalers want to know that place.
    /// The picture starts over if this changes anything.
    ///
    /// Light that arrives from the lamps still lands anywhere in a pixel.
    pub fn set_jitter(&mut self, jitter: Option<[f32; 2]>) {
        if self.jitter != jitter {
            self.jitter = jitter;
            self.restart();
        }
    }

    pub(super) fn jitter(&self) -> Option<[f32; 2]> {
        self.jitter
    }

    /// The film, and the light that came from the lamps to each pixel: X, Y and Z in two words
    /// each, the lower one first, with 16 bits behind the point.
    pub(super) fn films(&self) -> [&wgpu::Buffer; 2] {
        [&self.buffers.film, &self.buffers.splats]
    }

    /// Whole passes in the picture so far.
    pub fn passes(&self) -> u32 {
        self.passes
    }

    /// Width and height of the film.
    pub fn size(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    /// Four numbers for each pixel: X, Y and Z by paths from the eye, summed over the passes,
    /// and one more than the number of the first thing in the pixel, in the order of the
    /// shader. [`Tracer::read`] is easier to use.
    pub fn film(&self) -> &wgpu::Buffer {
        &self.buffers.film
    }

    /// Radius at which paths count as meeting in a pass.
    ///
    /// The mean over all passes gets rid of the blur and of the noise if the area shrinks as
    /// `pass^(alpha - 1)` with an `alpha` between 0 and 1. The error falls fastest with 2/3
    /// (Knaus and Zwicker 2011).
    pub fn radius_in(&self, pass: u32) -> f32 {
        self.settings.radius * libm::powf(pass as f32 + 1.0, -1.0 / 6.0)
    }

    /// Whether the film holds whole passes only. In between, some of its parts have more light
    /// than others.
    pub fn is_whole(&self) -> bool {
        self.next == Step::Start
    }

    /// Whether the next slice follows paths from the eye, not from the lamps.
    pub fn is_at_eye(&self) -> bool {
        match self.next {
            Step::Start => {
                matches!(self.settings.method, Method::Plain { .. }) || self.scene.lamps.is_empty()
            }
            Step::Lamps(_) | Step::Sort => false,
            Step::Eye(_) => true,
        }
    }

    /// Record one whole pass.
    ///
    /// A pass follows millions of paths, which can keep a slow graphics card busy for seconds.
    /// The system may then take the card away from the program, and the desktop stands still
    /// until it does. Use this for small films, and a [`super::Pacer`] for everything else.
    pub fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        while !self.encode_slice(gpu, encoder, u32::MAX).whole {}
    }

    /// Record a part of a pass with about `paths` paths, and say what it was. The next call goes
    /// on from there. How a pass is cut doesn't change the picture.
    pub fn encode_slice(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        paths: u32,
    ) -> Slice {
        // A dispatch can't have more groups than this. Each one follows 64 paths.
        const MOST_GROUPS: u32 = 65_535;
        let waves = self.waves();
        if self.next == Step::Start {
            self.fit(gpu);
        }
        let mut settings = self.settings_row(&waves);
        let plain = matches!(self.settings.method, Method::Plain { .. });
        if self.next == Step::Start {
            self.start_pass(gpu, encoder, &waves);
            self.next = if plain || settings.lamps == 0 {
                Step::Eye(0)
            } else {
                Step::Lamps(0)
            };
        }
        let step = self.next;
        let groups = (paths / 64).clamp(1, MOST_GROUPS);
        let mut run = |kernel: &Kernel, first: u32, groups: u32| {
            settings.first = first;
            gpu.record_write(encoder, &self.buffers.settings, &[settings]);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("volume-paths"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&kernel.pipeline);
            pass.set_bind_group(0, &kernel.group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        };
        let followed = match step {
            Step::Start | Step::Lamps(_) => {
                let first = if let Step::Lamps(first) = step {
                    first
                } else {
                    0
                };
                let groups = groups.min(self.paths.div_ceil(64) - first);
                run(&self.kernels.light, 64 * first, groups);
                self.next = if first + groups < self.paths.div_ceil(64) {
                    Step::Lamps(first + groups)
                } else if settings.connect > 0.0 || settings.merge > 0.0 {
                    Step::Sort
                } else {
                    Step::Eye(0)
                };
                64 * groups
            }
            Step::Sort => {
                let slots = (self.paths * SLOTS).div_ceil(256);
                for first in (0..slots).step_by(MOST_GROUPS as usize) {
                    let groups = MOST_GROUPS.min(slots - first);
                    run(&self.kernels.count_crowds, 256 * first, groups);
                }
                for first in (0..slots).step_by(MOST_GROUPS as usize) {
                    let groups = MOST_GROUPS.min(slots - first);
                    run(&self.kernels.thin_crowds, 256 * first, groups);
                }
                self.buffers.sort.encode(encoder);
                self.next = Step::Eye(0);
                0
            }
            Step::Eye(first) => {
                let tiles = self.width.div_ceil(8) * self.height.div_ceil(8);
                let groups = groups.min(tiles - first);
                run(
                    if plain {
                        &self.kernels.reference
                    } else {
                        &self.kernels.eyes
                    },
                    first,
                    groups,
                );
                self.next = if first + groups < tiles {
                    Step::Eye(first + groups)
                } else {
                    self.passes += 1;
                    Step::Start
                };
                64 * groups
            }
        };
        if self.next == Step::Start {
            self.spread_light(gpu, encoder, &settings, &waves);
        }
        Slice {
            from_eye: matches!(step, Step::Eye(_)),
            paths: followed,
            whole: self.next == Step::Start,
        }
    }

    /// What the shaders have to know for this scene and camera.
    fn needs(&self) -> Needs {
        let own = Needs {
            polar: self.polar || self.filter.is_some(),
            opening: self.opening.is_some(),
            ..Needs::default()
        };
        self.scene.needs.and(own)
    }

    /// Get the shaders and buffers that the scene needs.
    fn fit(&mut self, gpu: &GpuContext) {
        let needs = self.scene.needs;
        let map_rows = self.film_rows()
            + self.stress_rows()
            + self.order_rows()
            + self.mists.len() * mie::ROWS
            + self.scene.ices.len() * ICE_ROWS
            + self.mirrors.iter().map(Mirror::rows).sum::<usize>();
        if (needs.films || needs.stress || needs.gratings || needs.clouds || needs.ice)
            && MAPS + map_rows > self.buffers.table_rows
        {
            self.buffers.table_rows = MAPS + map_rows;
            self.buffers.tables = Buffers::tables(gpu, MAPS + map_rows);
            self.tables_changed = true;
            self.films_changed = true;
            self.stresses_changed = true;
            self.orders_changed = true;
            self.kernels.bind(gpu, &self.buffers);
        }
        let needs = self.needs();
        if needs == self.kernels.needs {
            return;
        }
        let buffers = &mut self.buffers;
        if needs.polar != buffers.polar {
            buffers.polar = needs.polar;
            (buffers.marks, buffers.sort) = Buffers::marks(gpu, buffers.paths, needs.polar);
            self.old_marks = self.paths < buffers.paths;
        }
        if needs.opening && !buffers.keeps {
            buffers.keeps = true;
            [buffers.film, buffers.splats] = Buffers::film(gpu, buffers.pixels, true);
            self.show.bind(gpu, buffers);
        }
        self.kernels = Kernels::new(gpu, buffers, self.kernels.grids, needs);
    }

    /// Work out the tables of the gratings in the scene that are new.
    fn find_orders(&mut self) {
        let mut before = std::mem::take(&mut self.orders);
        for thing in &self.scene.things {
            let Matter::Optic(Optic::Grating(grating)) = thing.source.matter else {
                continue;
            };
            if self.orders.iter().any(|(own, _)| *own == grating) {
                continue;
            }
            let old = before.iter().position(|(_, table)| table.is_for(&grating));
            let table = old.map_or_else(|| grating.table(), |old| before.swap_remove(old).1);
            self.orders.push((grating, table));
        }
        self.orders_changed = true;
    }

    /// The same for the clouds.
    fn find_mists(&mut self) {
        let mut before = std::mem::take(&mut self.mists);
        for mist in &self.scene.mists {
            let old = before.iter().position(|(own, _)| own == mist);
            let table = old.map_or_else(|| mist.table(), |old| before.swap_remove(old).1);
            self.mists.push((*mist, table));
        }
    }

    /// The same for rough surfaces with films.
    fn find_mirrors(&mut self) {
        let optics = (self.scene.things.iter().enumerate()).filter_map(|(at, thing)| {
            let Matter::Optic(optic) = &thing.source.matter else {
                return None;
            };
            let (film, map) = optic.varied(&self.films)?;
            Some(Mirror::new(at, &film, map))
        });
        self.mirrors = optics.collect();
    }

    /// Rows of all maps of films. Those of the stresses follow them.
    fn film_rows(&self) -> usize {
        self.films.iter().map(FilmMap::rows).sum()
    }

    /// Rows of all maps of stress. Those of the gratings follow them.
    fn stress_rows(&self) -> usize {
        self.stresses.iter().map(StressMap::rows).sum()
    }

    /// First row of the tables of the clouds.
    fn cloud_rows(&self) -> usize {
        MAPS + self.film_rows() + self.stress_rows() + self.order_rows()
    }

    /// Rows of the tables of all gratings. Those of the clouds follow them.
    fn order_rows(&self) -> usize {
        self.orders.iter().map(|(_, table)| table.rows.len()).sum()
    }

    /// Number of this pass, with those of the pictures before.
    fn number(&self) -> u32 {
        self.earlier.wrapping_add(self.passes)
    }

    fn start_pass(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, waves: &Waves) {
        if self.passes == 0 {
            let pixels = u64::from(self.width) * u64::from(self.height);
            encoder.clear_buffer(&self.buffers.film, 0, Some(16 * pixels));
            encoder.clear_buffer(&self.buffers.splats, 0, Some(24 * pixels));
            if let Some(timed) = &self.buffers.timed
                && let (Timing::Slices(slices), Some(buffers)) = (timed.timing, &timed.slices)
            {
                for buffer in buffers {
                    encoder.clear_buffer(buffer, 0, Some(4 * pixels * u64::from(slices)));
                }
            }
        }
        if let Some(timed) = &self.buffers.timed {
            let mut row = timed.row();
            row.far = self.scene.farthest;
            row.groups = self.scene.groups(waves);
            gpu.record_write(encoder, &timed.row, &[row]);
        }
        if self.old_marks {
            // The same keys that the shader gives to places that stay empty.
            let slots = self.buffers.paths * SLOTS;
            let empty = CELLS + slots.div_ceil(64);
            let first = self.paths * SLOTS;
            let keys: Vec<u32> = (first..slots).map(|slot| empty + slot / 64).collect();
            gpu.record_write_at(encoder, self.buffers.sort.keys(), first as usize, &keys);
            self.old_marks = false;
        }
        encoder.clear_buffer(&self.buffers.crowds, 0, None);
        gpu.record_write(
            encoder,
            &self.buffers.scene,
            &[self.scene.rows(waves, OPTICS)],
        );
        self.write_tables(gpu, encoder);
        self.write_optics(gpu, encoder, waves.lengths, OPTICS);
        self.fill_mirrors(gpu, encoder);
        if self.scene.has_drops {
            gpu.record_write(encoder, &self.buffers.tables, &drops::tables(waves.lengths));
        }
        let first = self.cloud_rows();
        for (at, (_, table)) in self.mists.iter().enumerate() {
            let rows = table.rows(waves.lengths);
            gpu.record_write_at(encoder, &self.buffers.tables, first + at * mie::ROWS, &rows);
        }
        self.fill_ice(gpu, encoder, waves);
        self.sum_gas(gpu, encoder, waves);
        self.buffers.levels.encode(gpu, encoder);
    }

    /// Work out what rough surfaces with films reflect at the wavelengths of this pass.
    fn fill_mirrors(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        if self.mirrors.is_empty() {
            return;
        }
        let fill = (self.mirror_fill).get_or_insert_with(|| MirrorFill::new(gpu, OPTICS));
        let buffers = [&self.buffers.scene, &self.buffers.tables];
        fill.encode(gpu, encoder, &self.mirrors, buffers);
    }

    /// Let the light of a pass that is done go through the opening of the camera.
    fn spread_light(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        settings: &SettingsRow,
        waves: &Waves,
    ) {
        let Some(opening) = &self.opening else {
            return;
        };
        let pass = OpeningPass {
            size: [settings.width, settings.height],
            edges: [settings.right, settings.up],
            lengths: waves.lengths,
            to_xyz: [settings.to_x, settings.to_y, settings.to_z],
            seed: settings.seed,
            number: settings.pass_number,
        };
        let spread = self.spread.get_or_insert_with(|| Spread::new(gpu));
        spread.encode(gpu, encoder, opening, &pass, &self.buffers.film);
    }

    /// Follow light through more crystals of ice.
    fn fill_ice(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, waves: &Waves) {
        let first = self.cloud_rows() + self.mists.len() * mie::ROWS;
        self.ices.truncate(self.scene.ices.len());
        let Some(sun) = self.scene.sun else {
            return;
        };
        for (at, ice) in self.scene.ices.iter().enumerate() {
            if at == self.ices.len() {
                self.ices.push(IceTable::new(gpu, *ice, sun));
            }
            let table = &mut self.ices[at];
            table.set(*ice, sun);
            let rows = (&self.buffers.tables, first + at * ICE_ROWS);
            table.encode(gpu, encoder, waves.lengths, rows);
        }
    }

    /// Find out which parts of the gas send how much light, to aim at the brightest ones.
    fn sum_gas(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, waves: &Waves) {
        let settings = self.settings_row(waves);
        let Some((_, gas)) = self.scene.glowing().filter(|_| settings.aim_gas > 0) else {
            return;
        };
        // The same as `blocks_of` in the shader.
        let side = gas.cells.into_iter().max().unwrap_or(1).div_ceil(64);
        let [x, y, z] = gas.cells.map(|cells| cells.div_ceil(side));
        let pairs = 1 + z + y * z + x * y * z;
        if pairs > self.buffers.gas_sums.1 {
            self.buffers.gas_sums = Buffers::gas_sums(gpu, pairs);
            self.kernels.bind(gpu, &self.buffers);
        }
        gpu.record_write(encoder, &self.buffers.settings, &[settings]);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("volume-gas-sums"),
            timestamp_writes: None,
        });
        let groups = [(y * z).div_ceil(64), z.div_ceil(64), 1];
        for (kernel, groups) in self.kernels.sums.iter().zip(groups) {
            pass.set_pipeline(&kernel.pipeline);
            pass.set_bind_group(0, &kernel.group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
    }

    /// The outlines of the shapes, and what doesn't depend on the scene.
    fn write_tables(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        if self.tables_changed {
            if !self.scene.shapes.is_empty() {
                gpu.record_write_at(encoder, &self.buffers.tables, SHAPES, &self.scene.shapes);
            }
            gpu.record_write_at(encoder, &self.buffers.tables, ROUGH, &rough::REFLECTED);
            self.tables_changed = false;
        }
        if self.films_changed && self.scene.needs.films {
            let rows: Vec<_> = self.films.iter().flat_map(FilmMap::packed).collect();
            if !rows.is_empty() {
                gpu.record_write_at(encoder, &self.buffers.tables, MAPS, &rows);
            }
            self.films_changed = false;
        }
        if self.stresses_changed && self.scene.needs.stress {
            let rows: Vec<_> = self.stresses.iter().flat_map(StressMap::packed).collect();
            if !rows.is_empty() {
                let first = MAPS + self.film_rows();
                gpu.record_write_at(encoder, &self.buffers.tables, first, &rows);
            }
            self.stresses_changed = false;
        }
        if self.orders_changed && self.scene.needs.gratings {
            let mut first = MAPS + self.film_rows() + self.stress_rows();
            for (_, table) in &self.orders {
                gpu.record_write_at(encoder, &self.buffers.tables, first, &table.rows);
                first += table.rows.len();
            }
            self.orders_changed = false;
        }
    }

    /// What the optics are made of at the wavelengths of a pass.
    fn write_optics(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        lengths: [f64; 4],
        first: usize,
    ) {
        if !self.needs().polar {
            return;
        }
        let mut next = MAPS;
        let mut place = |rows: usize, [across, down]: [u32; 2]| {
            let first = next as u32;
            next += rows;
            [first, across, down]
        };
        let films = self.films.iter().map(|map| place(map.rows(), map.size));
        let films = films.collect();
        let stresses = self.stresses.iter().map(|map| place(map.rows(), map.size));
        let stresses = stresses.collect();
        let gratings = (self.orders.iter())
            .map(|(grating, table)| (*grating, place(table.rows.len(), [0; 2])[0]))
            .collect();
        let mut maps = Maps {
            mirror: None,
            films,
            stresses,
            gratings,
            halves: self.stresses.iter().map(|map| map.half).collect(),
        };
        let edges = self.eye.edges(1.0);
        let clouds = self.cloud_rows();
        let skies = [clouds, clouds + self.mists.len() * mie::ROWS].map(|row| row as u32);
        let mut rows = optics::head(self.filter, edges, self.scene.sky_polar, skies).to_vec();
        let mut mirrors = clouds + self.mists.len() * mie::ROWS + self.scene.ices.len() * ICE_ROWS;
        for (at, thing) in self.scene.things.iter().enumerate() {
            if let Matter::Optic(optic) = &thing.source.matter {
                // Only for the paths. The guides have another wavelength.
                let own = self.mirrors.iter().find(|own| own.thing == at);
                maps.mirror = own.filter(|_| first == OPTICS).map(|own| {
                    let first = mirrors as u32;
                    mirrors += own.rows();
                    (*own, first)
                });
                rows.extend(optic.rows(&thing.source.shape, lengths, &maps));
            }
        }
        gpu.record_write_at(encoder, &self.buffers.tables, first, &rows);
    }

    /// Settings and things for one wavelength in nanometres, and the table and the numbers of
    /// [`Shape::Level`] that belong to them.
    pub(super) fn at_wavelength(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        nanometres: f64,
    ) -> (SettingsRow, SceneRows, [&wgpu::Buffer; 3]) {
        // There may have been no pass yet.
        self.fit(gpu);
        self.write_tables(gpu, encoder);
        self.buffers.levels.encode(gpu, encoder);
        let waves = Waves::only(nanometres);
        // The colours of films need more than one.
        let own = super::guides::FILM_LENGTHS;
        self.write_optics(gpu, encoder, own, OPTICS + OPTIC_ROWS);
        (
            self.settings_row(&waves),
            self.scene.rows(&waves, OPTICS + OPTIC_ROWS),
            [
                &self.buffers.tables,
                &self.buffers.gas,
                self.buffers.levels.numbers(),
            ],
        )
    }

    /// What its shaders know.
    pub(super) fn grids(&self) -> Grids {
        self.kernels.grids
    }

    /// The first lines of the shader of the [`super::Guides`], and what it needs besides.
    pub(super) fn guide_needs(&self) -> (String, Needs) {
        let needs = self.needs();
        (needs.first_lines(OPTICS + OPTIC_ROWS), needs)
    }

    /// The camera.
    pub(super) fn eye(&self) -> Eye {
        self.eye
    }

    /// The things of the scene in the order of the shader, with their numbers in the scene.
    pub(super) fn things(&self) -> impl Iterator<Item = (usize, &super::scene::Thing)> {
        let things = self.scene.things.iter().map(|thing| &thing.source);
        self.scene.order.iter().copied().zip(things)
    }

    /// How a picture with this many pixels is shown.
    fn show_row(&self, look: &Look, size: [u32; 2]) -> ShowRow {
        let white = look.white().xyz();
        let to_rgb = develop(white).transpose();
        let row = |row: DVec3| row.as_vec3().extend(0.0).to_array();
        let chosen = look
            .chosen
            .and_then(|chosen| self.scene.order.iter().position(|index| *index == chosen))
            .map_or(0, |place| place as u32 + 1);
        let edges = self.eye.edges(self.width as f32 / self.height as f32);
        let edge = Vec2::from_array(edges.map(Vec3::length));
        let speckle = self.laser.zip(self.opening).map(|(length, opening)| {
            let pixel = 2.0 * edge / Vec2::from_array(size.map(|size| size.max(1) as f32));
            Speckle::new(&self.eye, &opening, length.into(), pixel)
        });
        let patterns = match (&speckle, self.filter) {
            (None, _) => 0,
            (Some(_), Some(_)) => 1,
            (Some(_), None) => 2,
        };
        let speckle = speckle.unwrap_or(Speckle::NONE);
        ShowRow {
            to_rgb: [row(to_rgb.x_axis), row(to_rgb.y_axis), row(to_rgb.z_axis)],
            size: [self.width as f32, self.height as f32],
            passes: self.passes as f32,
            paths: self.paths as f32,
            chosen,
            share: 0.0,
            patterns,
            strength: speckle.strength,
            white: white.as_vec3(),
            slow: 0,
            across: speckle.across,
            pad_across: 0,
            along: speckle.along,
            pad_along: 0,
            edge: edge.to_array(),
            pad_edge: [0; 2],
            places: speckle.places,
        }
    }

    /// Record the picture so far into a texture with linear Rec. 709 colours, in the format
    /// `Rgba16Float` ([`Developer`] makes one and shows it). [`Look::exposure`] isn't applied yet.
    pub fn encode_picture(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        look: &Look,
    ) {
        let size = [target.texture().width(), target.texture().height()];
        gpu.record_write(encoder, &self.show.settings, &[self.show_row(look, size)]);
        draw_show(encoder, &self.show.pipeline, &self.show.group, target);
    }

    /// Wait for the film and read it: mean X, Y and Z of each pixel, row by row from the top.
    /// This makes sense when [`Tracer::is_whole`] says so.
    ///
    /// # Errors
    ///
    /// If the GPU can't be read.
    pub fn read(&self, gpu: &GpuContext) -> Result<Vec<[f32; 3]>, GpuError> {
        let pixels = (self.width * self.height) as usize;
        let film: Vec<[f32; 4]> = ferron_gpu::read_buffer(gpu, &self.buffers.film, pixels)?;
        let splats: Vec<[u64; 3]> = ferron_gpu::read_buffer(gpu, &self.buffers.splats, pixels)?;
        let scale = 1.0 / f64::from(self.passes.max(1));
        Ok(film
            .iter()
            .zip(&splats)
            .map(|(film, splat)| {
                std::array::from_fn(|i| {
                    ((f64::from(film[i]) + splat[i] as f64 / 65_536.0) * scale) as f32
                })
            })
            .collect())
    }

    /// The first thing in each pixel, as its number in the list of the scene.
    ///
    /// # Errors
    ///
    /// If the GPU can't be read.
    pub fn read_things(&self, gpu: &GpuContext) -> Result<Vec<Option<usize>>, GpuError> {
        let pixels = (self.width * self.height) as usize;
        let film: Vec<[f32; 4]> = ferron_gpu::read_buffer(gpu, &self.buffers.film, pixels)?;
        Ok(film
            .iter()
            .map(|pixel| {
                (pixel[3] as usize)
                    .checked_sub(1)
                    .map(|place| self.scene.order[place])
            })
            .collect())
    }

    fn settings_row(&self, waves: &Waves) -> SettingsRow {
        let scene = &self.scene;
        let [right, up] = self.eye.edges(self.width as f32 / self.height as f32);
        let bent = scene.mass[3] > 0.0;
        let lamps = scene.lamps.len() as u32;
        let paths = self.paths as f32;
        // A straight line joins nothing in curved space, and there is no path from a scene
        // without lamps.
        let joints = |on: bool| on && !bent && lamps > 0;
        let on = |on: bool, value: f32| if on { value } else { 0.0 };
        let pixel = 2.0 * up.length() / self.height as f32;
        let blurred = (self.opening).is_some_and(|opening| opening.blur() > pixel);
        let (aim_lamp, aim_eye, connect, merge) = match self.settings.method {
            Method::Plain { aim } => (on(joints(aim), 1.0), 0.0, 0.0, 0.0),
            Method::Joined(ways) => (
                on(joints(true), 1.0),
                on(joints(ways.aim_eye) && !blurred, paths),
                on(joints(ways.connect), 1.0),
                on((ways.merge || bent) && lamps > 0, paths),
            ),
        };
        let solids = scene.solids_at(self.eye.place.as_dvec3());
        let [radius, stray] = self.spot();
        let levels = scene.things.iter();
        let levels = levels.filter(|thing| matches!(thing.source.shape, Shape::Level(_)));
        let [red, blue] = waves.primaries();
        SettingsRow {
            eye: self.eye.place,
            solids,
            ahead: self.eye.ahead.normalize(),
            width: self.width,
            right,
            height: self.height,
            up,
            pass_number: self.number(),
            to_x: waves.to_xyz.map(|xyz| xyz.x as f32),
            to_y: waves.to_xyz.map(|xyz| xyz.y as f32),
            to_z: waves.to_xyz.map(|xyz| xyz.z as f32),
            seed: self.settings.seed,
            things: scene.things.len() as u32,
            lamps,
            bounces: self.settings.bounces.clamp(1, 250),
            paths: self.paths,
            slots: SLOTS,
            cells: CELLS,
            farthest: scene.farthest.max(scene.middle.distance(self.eye.place)),
            radius,
            aim_lamp,
            aim_eye,
            connect,
            merge,
            merge_all: u32::from(bent),
            targets: scene.targets.len() as u32,
            first: 0,
            fog_absorb: [0.0; 4],
            fog_scatter: scene.air.scatter,
            fog_lean: lean(scene.air, (&scene.mists, &scene.ices)),
            sky_kind: match scene.sky {
                Sky::Even(_) => 0,
                Sky::Day { .. } | Sky::Clear { .. } => 1,
                Sky::Stars(_) => 2,
            },
            drops: 0,
            sky_low: waves.light(&scene.sky_low),
            sky_high: waves.light(&scene.sky_high),
            mass: scene.mass,
            middle: scene.middle,
            rough: ROUGH as u32,
            shift: shift_in(self.number()),
            split: split_in(self.settings.seed, self.number()),
            jitter: self.jitter.unwrap_or_default(),
            jittered: u32::from(self.jitter.is_some()),
            aim_gas: match self.settings.method {
                Method::Plain { aim: false } => 0,
                _ if bent => 0,
                _ => scene.glowing().map_or(0, |(thing, _)| thing + 1),
            },
            stray,
            levels: levels.count() as u32,
            pad: [0; 2],
            red,
            blue,
        }
    }

    /// The radius of the spot in which paths meet in the next pass, and how far from the end of a
    /// path from the eye it may be.
    ///
    /// In a film, the spot is where the path ends and has the whole radius. A path from a lamp then
    /// lights a disc of many pixels, and over many passes the discs add up to a smooth picture. In
    /// a single pass, a program that takes noise away would think that the discs belong to the
    /// scene. There, the spot is as large as a pixel, and somewhere else within the radius for each.
    fn spot(&self) -> [f32; 2] {
        let whole = self.radius_in(self.passes);
        if self.balance.is_none() {
            return [whole, 0.0];
        }
        let [_, up] = self.eye.edges(1.0);
        let far = self.scene.middle.distance(self.eye.place);
        let pixel = 2.0 * far * up.length() / self.height as f32;
        let spot = (SPOT * pixel).clamp(SMALLEST_SPOT * whole, whole);
        [spot, whole]
    }
}

/// Where the choice between the four wavelengths starts in a pass. The passes fill the numbers
/// from 0 to 1 evenly. In base 3 they do so together with the wavelengths, which are in base 2.
fn split_in(seed: u32, pass: u32) -> f32 {
    let (mut left, mut part, mut sum) = (pass, 1.0 / 3.0, 0.0);
    while left > 0 {
        sum += f64::from(left % 3) * part;
        left /= 3;
        part /= 3.0;
    }
    // Another start for each seed, by the golden ratio.
    let start = f64::from(seed.wrapping_mul(2_654_435_769)) / 4_294_967_296.0;
    (sum + start).fract() as f32
}

/// How the shader is told where haze sends light: up to 1 is the number of the formula, 2 is the
/// table for drops, and from 3 on there is a table for each kind of small drops. From -2 on down, there is
/// one for each kind of ice.
fn lean(haze: Haze, (mists, ices): (&[Mist], &[Ice])) -> f32 {
    match haze.toward {
        Toward::Ahead(lean) => lean.clamp(-0.98, 0.98),
        Toward::Drops => 2.0,
        Toward::Small(mist) => 3.0 + mists.iter().position(|own| *own == mist).unwrap_or(0) as f32,
        Toward::Ice(ice) => -2.0 - ices.iter().position(|own| *own == ice).unwrap_or(0) as f32,
    }
}

/// A scene in the order of the shader, with its spectra.
struct Prepared {
    /// Number in the scene of each thing here. Those that light goes through come first.
    order: Vec<usize>,
    things: Vec<PreparedThing>,
    lamps: Vec<PreparedLamp>,
    /// Smooth things, which make sharp patterns.
    targets: Vec<u32>,
    /// Rows of the table.
    shapes: Vec<[f32; 4]>,
    air: Haze,
    sky: Sky,
    /// Towards the Sun, and the radius of its disc in degrees.
    sun: Option<(Vec3, f32)>,
    sky_low: Spectrum,
    sky_high: Spectrum,
    mass: [f32; 4],
    middle: Vec3,
    farthest: f32,
    has_drops: bool,
    /// All kinds of small drops in it.
    mists: Vec<Mist>,
    /// All kinds of ice.
    ices: Vec<Ice>,
    needs: Needs,
    sky_polar: SkyPolar,
}

struct PreparedThing {
    source: super::scene::Thing,
    row: ThingRow,
    colour: Spectrum,
    other: Spectrum,
    glass: Option<super::spectrum::Glass>,
    absorb: Spectrum,
    /// First of its rows, after the first ones of all optics.
    optic: Option<u32>,
}

struct PreparedLamp {
    row: LampRow,
    glow: Spectrum,
}

const BLACK: Spectrum = Spectrum([0.0; super::spectrum::SAMPLES]);
const NO_THING: u32 = u32::MAX;

impl Prepared {
    fn new(scene: &Scene) -> Self {
        let mut order: Vec<usize> = (0..scene.things.len()).collect();
        order.sort_by_key(|index| !scene.things[*index].is_clear());
        let hazes = scene.things.iter().filter_map(|thing| match thing.matter {
            Matter::Cloud(haze) | Matter::Glass { haze, .. } => Some(haze),
            _ => None,
        });
        let hazes: Vec<Haze> = std::iter::once(scene.air)
            .chain(hazes)
            .filter(|haze| haze.scatter > 0.0)
            .collect();
        let (mut mists, mut ices) = (Vec::new(), Vec::new());
        for haze in &hazes {
            match haze.toward {
                Toward::Small(mist) if !mists.contains(&mist) => mists.push(mist),
                Toward::Ice(ice) if !ices.contains(&ice) => ices.push(ice),
                _ => {}
            }
        }
        let mut shapes = Vec::new();
        let mut things = Vec::new();
        for index in &order {
            things.push(prepare_thing(
                &scene.things[*index],
                &mut shapes,
                (&mists, &ices),
            ));
        }
        let (middle, reach) = scene.bounds();
        let (sky_low, sky_high) = match scene.sky {
            Sky::Even(radiance) => (Spectrum([radiance; 32]), BLACK),
            Sky::Day { low, high } | Sky::Clear { low, high, .. } => {
                (bright_colour(low), bright_colour(high))
            }
            // Stars from red giants to hot blue ones. The shader reads the colours of the
            // second one backwards for blue stars.
            Sky::Stars(radiance) => (
                scaled(Spectrum::glow(5200.0), radiance),
                Spectrum::glow(3900.0),
            ),
        };
        let mut prepared = Self {
            order,
            things,
            lamps: Vec::new(),
            targets: Vec::new(),
            shapes,
            air: scene.air,
            sky: scene.sky,
            sun: scene.sun.map(|sun| (sun.toward, sun.radius)),
            sky_low,
            sky_high,
            mass: scene
                .mass
                .map_or([0.0; 4], |mass| mass.place.extend(mass.radius).to_array()),
            middle,
            farthest: 1.5 * reach,
            has_drops: false,
            mists: Vec::new(),
            ices: Vec::new(),
            needs: Needs::default(),
            sky_polar: SkyPolar::default(),
        };
        if let Some(sun) = scene.sun {
            prepared.sky_polar = SkyPolar {
                sun: sun.toward.normalize(),
                near: 1.05 * sun.radius.to_radians(),
                most: 0.0,
            };
            if let Sky::Clear { most, .. } = scene.sky {
                prepared.needs.polar = true;
                prepared.sky_polar.most = most.clamp(0.0, 1.0);
            }
        }
        // Where the rows of each optic are, after those for the whole scene.
        let mut optic_rows = optics::HEAD;
        for thing in &mut prepared.things {
            if let Matter::Optic(optic) = &thing.source.matter {
                prepared.needs = prepared.needs.and(optic.needs());
                thing.optic = Some(optic_rows as u32);
                let shape = &thing.source.shape;
                optic_rows += optic.rows(shape, [550.0; 4], &Maps::default()).len();
            }
        }
        if !mists.is_empty() {
            prepared.needs.polar = true;
            prepared.needs.clouds = true;
        }
        if !ices.is_empty() {
            prepared.needs.polar = true;
            prepared.needs.ice = true;
        }
        (prepared.mists, prepared.ices) = (mists, ices);
        prepared.has_drops = hazes.iter().any(|haze| haze.toward == Toward::Drops);
        for (place, thing) in prepared.things.iter().enumerate() {
            let smooth = match thing.source.matter {
                Matter::Glass { .. } | Matter::Stained { .. } => true,
                Matter::Metal { roughness, .. } | Matter::Mirror { roughness, .. } => {
                    roughness < GUIDED
                }
                Matter::Optic(optic) => optic.is_smooth(),
                _ => false,
            };
            if smooth {
                prepared.targets.push(place as u32);
            }
        }
        prepared.add_lamps(scene, reach);
        prepared
    }

    fn add_lamps(&mut self, scene: &Scene, reach: f32) {
        use std::f32::consts::{PI, TAU};
        let mut powers = Vec::new();
        if let Some(sun) = scene.sun {
            let cone = f64::from(sun.radius).to_radians();
            // 2 pi (1 - cos), without losing digits.
            let half = libm::sin(0.5 * cone);
            let solid = (4.0 * std::f64::consts::PI * half * half) as f32;
            let disc = 1.02 * reach;
            powers.push(sun.strength * PI * disc * disc);
            self.lamps.push(PreparedLamp {
                row: LampRow {
                    facing: sun.toward.normalize(),
                    thing: NO_THING,
                    cone: libm::cos(cone) as f32,
                    disc,
                    // Without the chance to start here, which comes below.
                    flow: 1.0 / (solid * PI * disc * disc),
                    ..LampRow::zeroed()
                },
                glow: scaled(sun.colours.spectrum(), sun.strength / solid),
            });
        }
        for place in 0..self.things.len() {
            let thing = &self.things[place];
            let Matter::Lamp(Lamp {
                colours,
                radiance,
                spread,
            }) = thing.source.matter
            else {
                continue;
            };
            let area = match thing.source.shape {
                Shape::Ball(radius) => 2.0 * TAU * radius * radius,
                Shape::Disc(outer, inner) => PI * (outer * outer - inner * inner),
                Shape::Sheet([x, y]) => 4.0 * x * y,
                // `Scene::check` lets no other shape be a lamp.
                _ => 0.0,
            };
            let everywhere = spread >= 90.0;
            let spread = spread.clamp(0.05, 90.0).to_radians();
            let sine = libm::sinf(spread);
            powers.push(radiance * area * PI * sine * sine);
            let row = LampRow {
                facing: thing.source.turn * Vec3::Z,
                thing: place as u32,
                area,
                cone: if everywhere { 0.0 } else { libm::cosf(spread) },
                flow: 1.0 / (area * PI * sine * sine),
                // A lamp can stand in water, for example. Ask at a point of it, because its
                // centre could be in a glass bulb.
                solids: self.solids_at(thing.source.place.as_dvec3()),
                ..LampRow::zeroed()
            };
            self.things[place].row.lamp = self.lamps.len() as u32;
            self.lamps.push(PreparedLamp {
                row,
                glow: scaled(colours.spectrum(), radiance),
            });
        }
        // Where the smooth things are a small part of the scene, hardly any other path meets them.
        let targets = self.targets.iter();
        let smooth: f32 = targets
            .map(|place| {
                let reach = self.things[*place as usize].row.reach;
                reach * reach
            })
            .sum();
        let guided = if smooth < 0.01 * reach * reach {
            0.95
        } else {
            0.6
        };
        let total: f32 = powers.iter().sum();
        let count = self.lamps.len() as f32;
        for (lamp, power) in self.lamps.iter_mut().zip(powers) {
            lamp.row.start = if total > 0.0 {
                power / total
            } else {
                1.0 / count
            };
            lamp.row.aim = 1.0 / count;
            lamp.row.flow *= lamp.row.start;
            // A narrow beam can't choose where to go.
            if !self.targets.is_empty() && (lamp.row.disc > 0.0 || lamp.row.cone < 0.9) {
                lamp.row.guided = guided;
            }
        }
    }

    /// The gas that glows, if there is any, and its number.
    fn glowing(&self) -> Option<(u32, &Gas)> {
        let mut gases = (0_u32..).zip(&self.things);
        gases.find_map(|(place, thing)| match &thing.source.matter {
            Matter::Gas(gas) if gas.brightness > 0.0 && gas.white < 1.0 => Some((place, gas)),
            _ => None,
        })
    }

    /// Bits of the solids that a place is in.
    fn solids_at(&self, place: DVec3) -> u32 {
        self.things
            .iter()
            .enumerate()
            .filter(|(_, thing)| thing.source.is_clear() && thing.source.contains(place))
            .fold(0, |bits, (index, _)| bits | 1 << index)
    }

    /// The group index of each thing at the wavelengths of a pass.
    fn groups(&self, waves: &Waves) -> [[f32; 4]; super::scene::MOST_THINGS] {
        std::array::from_fn(|place| {
            let thing = self.things.get(place);
            let Some((thing, glass)) = thing.and_then(|thing| Some((thing, thing.glass?))) else {
                return [1.0; 4];
            };
            // Where the colours don't part, they shouldn't come one after the other either.
            let flat = matches!(thing.source.shape, Shape::Cut(_));
            waves.bent(|length| glass.group_index(length), flat)
        })
    }

    /// Everything at the wavelengths of a pass. The rows of the optics start at `optics`.
    fn rows(&self, waves: &Waves, optics: usize) -> SceneRows {
        let mut rows = SceneRows::zeroed();
        for (row, thing) in rows.things.iter_mut().zip(&self.things) {
            *row = thing.row;
            if let Some(first) = thing.optic {
                row.lamp = optics as u32 + first;
            }
            if let Matter::Gas(gas) = thing.source.matter {
                let parts = waves.glow();
                row.colour = parts.map(|[light, _]| gas.brightness * light as f32);
                row.other = parts.map(|[_, kelvin]| kelvin as f32);
                row.absorb = [gas.thickness * (1.0 - gas.white); 4];
                row.index = [1.0; 4];
                continue;
            }
            [row.colour, row.other] = if thing.row.matter == 1 {
                waves.metal([&thing.colour, &thing.other])
            } else {
                [&thing.colour, &thing.other].map(|part| waves.part(part))
            };
            row.absorb = waves.absorbed(&thing.absorb);
            row.index = match thing.glass {
                Some(glass) => {
                    let flat = matches!(thing.source.shape, Shape::Cut(_));
                    let index = waves.bent(|length| glass.index(length), flat);
                    // The next number, so that a plate under stress has faces even in a liquid with
                    // the same index. Lines that join paths ignore faces between equals, and they
                    // don't know what stress does.
                    match thing.source.matter {
                        Matter::Optic(Optic::Stressed(_)) => index.map(f32::next_up),
                        _ => index,
                    }
                }
                None => match thing.source.matter {
                    Matter::Optic(Optic::Crystal(block)) => {
                        let index = |length| block.crystal.index(length)[0];
                        waves.lengths.map(|length| (index(length) as f32).next_up())
                    }
                    _ => [1.0; 4],
                },
            };
        }
        for (row, lamp) in rows.lamps.iter_mut().zip(&self.lamps) {
            *row = lamp.row;
            row.glow = waves.light(&lamp.glow);
        }
        rows.targets[..self.targets.len()].copy_from_slice(&self.targets);
        rows
    }
}

/// Where the choice of how far the cells of gas are moved starts in a pass, evenly over the passes
/// (Roberts' sequence, after the golden ratio in three dimensions).
fn shift_in(pass: u32) -> Vec3 {
    let part = |step: f64| {
        let at = 0.5 + step * f64::from(pass);
        (at - libm::floor(at)) as f32
    };
    Vec3::new(
        part(0.819_172_513_396_164_4),
        part(0.671_043_606_703_789_3),
        part(0.549_700_477_901_970_2),
    )
}

fn scaled(spectrum: Spectrum, by: f32) -> Spectrum {
    Spectrum(spectrum.0.map(|value| value * by))
}

/// The spectrum of a colour that can be brighter than one.
fn bright_colour(rgb: [f32; 3]) -> Spectrum {
    let most = rgb.into_iter().fold(1e-6, f32::max);
    scaled(Spectrum::colour(rgb.map(|part| part / most)), most)
}

fn prepare_thing(
    thing: &super::scene::Thing,
    shapes: &mut Vec<[f32; 4]>,
    kinds: (&[Mist], &[Ice]),
) -> PreparedThing {
    let first = (SHAPES + shapes.len()) as u32;
    let (shape, size) = match &thing.shape {
        Shape::Ball(radius) => (0, [*radius, 0.0, 0.0, 0.0]),
        Shape::Cut(planes) => {
            shapes.extend(planes.iter().map(|plane| plane.to_array()));
            (1, [0.0; 4])
        }
        Shape::Turned(pieces) => {
            for piece in pieces {
                shapes.extend(match *piece {
                    Piece::Side {
                        low,
                        high,
                        square: [a, b, c],
                        outer,
                    } => [
                        [low, high, 1.0, if outer { 1.0 } else { -1.0 }],
                        [a, b, c, 0.0],
                    ],
                    Piece::Flat { at, from, to, up } => [
                        [at, at, 0.0, if up { 1.0 } else { -1.0 }],
                        [from, to, 0.0, 0.0],
                    ],
                });
            }
            (2, [0.0; 4])
        }
        Shape::Water { half, waves } => {
            let bending: f32 = waves
                .iter()
                .map(|wave| {
                    let [x, z] = wave.number;
                    wave.height * (x * x + z * z)
                })
                .sum();
            shapes.push([bending, 0.0, 0.0, 0.0]);
            shapes.extend(
                waves
                    .iter()
                    .map(|wave| [wave.number[0], wave.number[1], wave.height, wave.phase]),
            );
            let crest = waves.iter().map(|wave| wave.height).sum();
            (3, half.extend(crest).to_array())
        }
        Shape::Sheet([x, y]) => (4, [*x, *y, 0.0, 0.0]),
        Shape::Disc(outer, inner) => (5, [*outer, *inner, 0.0, 0.0]),
        Shape::Tiled(radius, rows) => (6, [*radius, *rows as f32, 0.0, 0.0]),
        Shape::Level(level) => (7, level.half.extend(0.0).to_array()),
    };
    let added = SHAPES as u32 + shapes.len() as u32 - first;
    let (first, count) = match thing.shape {
        // The first row holds the slope.
        Shape::Water { .. } => (first + 1, added - 1),
        Shape::Turned(_) => (first, added / 2),
        _ => (first, added),
    };
    let mut prepared = PreparedThing {
        row: ThingRow {
            turn: thing.turn.normalize().to_array(),
            place: thing.place,
            reach: thing.shape.reach(),
            size,
            shape,
            first,
            count,
            ..ThingRow::zeroed()
        },
        source: thing.clone(),
        colour: BLACK,
        other: BLACK,
        glass: None,
        absorb: BLACK,
        optic: None,
    };
    let row = &mut prepared.row;
    match thing.matter {
        Matter::Matte { colour, squares } => {
            prepared.colour = Spectrum::colour(colour);
            if let Some((size, other)) = squares {
                row.squares = size;
                prepared.other = Spectrum::colour(other);
            }
        }
        Matter::Painted => row.squares = -1.0,
        Matter::Stained { glass, depth } => {
            row.matter = 3;
            row.squares = -depth.max(1e-6);
            prepared.glass = Some(glass);
        }
        Matter::Metal { metal, roughness } => {
            row.matter = 1;
            row.roughness = roughness;
            [prepared.colour, prepared.other] = metal.index();
        }
        Matter::Mirror { colour, roughness } => {
            row.matter = 2;
            row.roughness = roughness;
            prepared.colour = Spectrum::colour(colour);
        }
        Matter::Glass {
            glass,
            tint,
            depth,
            haze,
        } => {
            row.matter = 3;
            row.scatter = haze.scatter;
            row.lean = lean(haze, kinds);
            prepared.glass = Some(glass);
            // What is left after `depth` gives the part absorbed for each metre.
            let left = Spectrum::colour(tint);
            prepared.absorb = Spectrum(
                left.0
                    .map(|part| -libm::logf(part.max(1e-4)) / depth.max(1e-6)),
            );
        }
        Matter::Cloud(haze) => {
            row.matter = 4;
            row.scatter = haze.scatter;
            row.lean = lean(haze, kinds);
        }
        Matter::Gas(gas) => {
            // Without its cells, gas is a cloud.
            row.matter = 4;
            row.scatter = gas.thickness * gas.white;
            row.cells = gas.cells;
            row.roughness = f32::from(u8::from(gas.by_mass));
            let half = thing.shape.half_block().unwrap_or(Vec3::ONE);
            row.size = half.extend(0.0).to_array();
        }
        Matter::Lamp(_) => row.matter = 5,
        Matter::Optic(optic) => {
            row.matter = optic.matter();
            row.roughness = optic.roughness();
            prepared.glass = optic.glass();
            if let Some(index) = optic.metal() {
                [prepared.colour, prepared.other] = index;
            }
        }
    }
    prepared
}

/// Fills the target with `entry` of `shaders/volume_show.wgsl`.
fn show_pipeline(gpu: &GpuContext, entry: &str) -> wgpu::RenderPipeline {
    let source = [
        include_str!("../shaders/volume_show.wgsl"),
        include_str!("../shaders/volume_speckle.wgsl"),
    ]
    .concat();
    let shader = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("volume_show.wgsl"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    gpu.device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("volume-show"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("corner"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets: &[Some(FILM_FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        })
}

fn draw_show(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::RenderPipeline,
    group: &wgpu::BindGroup,
    target: &wgpu::TextureView,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("volume-show"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        ..Default::default()
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..3, 0..1);
}

fn show_settings(gpu: &GpuContext) -> wgpu::Buffer {
    gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("volume-show-settings"),
        size: size_of::<ShowRow>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl Show {
    fn new(gpu: &GpuContext, buffers: &Buffers) -> Self {
        let pipeline = show_pipeline(gpu, "picture");
        let settings = show_settings(gpu);
        let group = Self::group(gpu, &pipeline, &settings, buffers);
        Self {
            pipeline,
            group,
            settings,
        }
    }

    fn bind(&mut self, gpu: &GpuContext, buffers: &Buffers) {
        self.group = Self::group(gpu, &self.pipeline, &self.settings, buffers);
    }

    fn group(
        gpu: &GpuContext,
        pipeline: &wgpu::RenderPipeline,
        settings: &wgpu::Buffer,
        buffers: &Buffers,
    ) -> wgpu::BindGroup {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("volume-show"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: settings.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buffers.film.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buffers.splats.as_entire_binding(),
                },
            ],
        })
    }
}

/// Format of the picture before tone mapping.
pub const FILM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Shows the film of a [`Tracer`] on a screen or in an image, with the tones of a photograph
/// (AgX).
pub struct Developer {
    tones: AgxPresentPass,
    size: [u32; 2],
    picture: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    /// To show clear pictures, once there are any.
    clear: Option<(wgpu::RenderPipeline, wgpu::Buffer)>,
}

/// A picture that a denoiser made.
#[derive(Clone, Copy)]
pub struct Clear<'a> {
    /// The picture, with colours like those of [`LiveFilm::light`]. It may have any size.
    pub picture: &'a wgpu::TextureView,
    /// The pictures that it comes from.
    pub live: &'a LiveFilm,
    /// A film of the same view, and how much of it is mixed in, from 0 to 1.
    pub film: Option<(&'a Tracer, f32)>,
}

impl Developer {
    /// Prepare to draw on targets with a format.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        Self {
            tones: AgxPresentPass::new(gpu, format),
            size: [0; 2],
            picture: None,
            clear: None,
        }
    }

    /// Record the picture so far into `target`, which is `size` pixels large. In the middle of a
    /// pass, this draws the picture from before it.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        tracer: &Tracer,
        look: &Look,
        target: &wgpu::TextureView,
        size: [u32; 2],
    ) {
        let (view, group) = self.picture(gpu, size);
        if tracer.is_whole() && tracer.passes() > 0 {
            tracer.encode_picture(gpu, encoder, &view, look);
        }
        self.tones
            .encode(gpu, encoder, &group, target, look.exposure, None);
    }

    /// Record a clear picture into `target`, which is `size` pixels large.
    pub fn encode_clear(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        clear: &Clear<'_>,
        look: &Look,
        target: &wgpu::TextureView,
        size: [u32; 2],
    ) {
        let (film, share) = clear.film.unwrap_or((clear.live.film(), 0.0));
        let row = ShowRow {
            share,
            ..film.show_row(look, size)
        };
        let light = clear.live.light().create_view(&Default::default());
        self.encode_upscaled(
            gpu,
            encoder,
            [clear.picture, &light],
            (film, row),
            look,
            target,
            size,
        );
    }

    /// Record the last moment of a film in slow motion into `target`, which is `size` pixels large. If a
    /// denoiser made a `clear` picture of [`SlowFilm::light`], that is shown, and how much of the light
    /// itself is mixed in goes from 0 to 1.
    #[expect(
        clippy::too_many_arguments,
        reason = "one more than for the other pictures, and those would hide more in a struct"
    )]
    pub fn encode_slow(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        slow: &SlowFilm,
        clear: Option<(&wgpu::TextureView, f32)>,
        look: &Look,
        target: &wgpu::TextureView,
        size: [u32; 2],
    ) {
        let light = slow.light().create_view(&Default::default());
        let (clear, share) = clear.unwrap_or((&light, 0.0));
        let row = ShowRow {
            share,
            slow: 1,
            ..slow.film().show_row(look, size)
        };
        let film = (slow.film(), row);
        self.encode_upscaled(gpu, encoder, [clear, &light], film, look, target, size);
    }

    /// Record a picture of any size, with the light that it comes from for the outline, and the film
    /// behind it.
    #[expect(
        clippy::too_many_arguments,
        reason = "the public functions that share it need them all"
    )]
    fn encode_upscaled(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        [clear, light]: [&wgpu::TextureView; 2],
        (tracer, row): (&Tracer, ShowRow),
        look: &Look,
        target: &wgpu::TextureView,
        size: [u32; 2],
    ) {
        let (view, group) = self.picture(gpu, size);
        let (pipeline, settings) = self
            .clear
            .get_or_insert_with(|| (show_pipeline(gpu, "clear_picture"), show_settings(gpu)));
        gpu.record_write(encoder, settings, &[row]);
        let [film, splats] = tracer.films().map(wgpu::Buffer::as_entire_binding);
        let entries: Vec<_> = (0..)
            .zip([
                settings.as_entire_binding(),
                film,
                splats,
                wgpu::BindingResource::TextureView(clear),
                wgpu::BindingResource::TextureView(light),
            ])
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
            .collect();
        let shown = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("volume-clear"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        draw_show(encoder, pipeline, &shown, &view);
        self.tones
            .encode(gpu, encoder, &group, target, look.exposure, None);
    }

    /// The picture before the tones of the screen.
    fn picture(
        &mut self,
        gpu: &GpuContext,
        size: [u32; 2],
    ) -> (wgpu::TextureView, wgpu::BindGroup) {
        if self.size != size {
            self.picture = None;
            self.size = size;
        }
        self.picture
            .get_or_insert_with(|| {
                let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("volume-picture"),
                    size: wgpu::Extent3d {
                        width: size[0].max(1),
                        height: size[1].max(1),
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FILM_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
                let view = texture.create_view(&Default::default());
                let group = self.tones.create_bind_group(gpu, &view);
                (view, group)
            })
            .clone()
    }
}
