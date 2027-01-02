//! Photons while a game runs.

use std::thread::JoinHandle;

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, GpuError, GpuTimers, Later, PrefixSum};
use glam::Vec3;

use crate::crowd::{LAMP_GONE, Level, SKY_CHANGED, ShinerRow};
use crate::layout::{Kind, layout};
use crate::stage::WorldLayouts;
use crate::{Bands, Eye, LightError, Stage};

/// Bins of directions for each thing that shines, and of places for the Sun, as in
/// `live_photons.wgsl`.
const SHINER_BINS: u32 = 64;
const SUN_BINS: u32 = 4 * 64 * 64;
const FIRE_BINS: u32 = 64;
/// Most things that shine whose photons can go where they are useful. The rest only lights what one can
/// see from it.
const MOST_SHINERS: u32 = 1 << 14;
/// Cells that share one place in the table, and bytes in `Cell`, `Catch`, `Note` and `Pixel` in `live.wgsl`.
const SLOTS: u32 = 8;
const CELL: u32 = 32;
const CATCH: u32 = 104;
const NOTE: u32 = 192;
const PIXEL: u32 = 64;
/// Bytes in a `Found` in `live.wgsl`.
const FOUND: u32 = 48;
/// Bytes in a `Veil` and a `Glow` in `live_haze.wgsl`, and where the second is bound.
const VEIL: u32 = 64;
const GLOW: u32 = 24;
const GLOWS: u32 = 25;
/// Bytes in a `Flight` and an `Asked` in `live_gather.wgsl`, the numbers before its lists, how many groups are next to
/// each other, and the rounds of questions that have dispatches of their own.
const FLIGHT: u32 = 64;
const ASKED: u32 = 40;
const LISTS: u32 = 7;
const ROW: u32 = 1024;
const ROUNDS: u32 = 3;
/// Bytes in a `Traveller` in `live_photons.wgsl`, and the most of them in each list.
const TRAVELLER: u32 = 80;
const MOST_TRAVELLERS: u32 = 1 << 18;
/// Bytes in a `Find` and a `Job` in `live_settle.wgsl`, and the most jobs.
const FIND: u32 = 16;
const JOB: u32 = 32;
const JOBS: u32 = 1 << 20;
/// A step can't go through more of them at once.
const MOST_CELLS: u32 = 1 << 21;
/// Guides for rays, and bytes in a `Guide` in `live_guide.wgsl`.
const GUIDES: u32 = 1 << 15;
const GUIDE: u32 = 32 + 3 * 1024 + 64 + 6 * 128 + 32 + 16;
/// Those after them, for the lamps in each part of a picture with haze: see `live_veil.wgsl`. There are at most so many parts
/// next to each other and so many rows, and each is at least so many pixels wide. With more, guides wouldn't fit into the
/// largest buffer that every device takes.
const TILES: [u32; 2] = [40, 23];
const TILE: u32 = 16;
/// Bytes in a `Spots` there, one for each guide, and where they are bound.
const SPOT_LIST: u32 = 6 * 64 + 16;
const SPOTS: u32 = 28;

/// How much work to do for a picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Effort {
    /// Photons that start in each picture, up to 4,194,240.
    pub photons: u32,
    /// The size of the cells that catch them, as a part of their distance.
    pub coarse: f32,
    /// The same for light that glass and mirrors bring together, in pixels.
    pub fine: f32,
    /// Pictures that cells remember. While nothing moves for long, it gets up to four times as many, because
    /// the light that is still wrong a little changes more slowly then.
    pub remember: u32,
    /// Most cells, rounded up to a power of two, up to 1 << 21. Each takes up to 357 bytes. If more than a quarter
    /// of them are in use, those that no picture wants any more are forgotten sooner than after 120 pictures. To
    /// find them again costs time: large places with many leaves are faster with 1 << 21. If nearly all are in
    /// use, some get left out, and which ones is not the same in every run.
    pub cells: u32,
    /// Part of the photons that go where others were useful, instead of everywhere.
    pub learned: f32,
}

impl Default for Effort {
    fn default() -> Self {
        Self {
            photons: 1 << 17,
            coarse: 0.02,
            fine: 2.5,
            remember: 64,
            cells: 1 << 19,
            learned: 0.8,
        }
    }
}

/// `Live` in `live.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Settings {
    eye: Vec3,
    frame: u32,
    right: Vec3,
    width: u32,
    up: Vec3,
    height: u32,
    ahead: Vec3,
    spread: f32,
    old_eye: Vec3,
    seed: u32,
    old_right: Vec3,
    paths: u32,
    old_up: Vec3,
    bins: u32,
    old_ahead: Vec3,
    shiners: u32,
    sun_right: Vec3,
    coarse: f32,
    sun_up: Vec3,
    fine: f32,
    middle: Vec3,
    radius: f32,
    jitter: [f32; 2],
    unit: f32,
    buckets: u32,
    lamps_share: f32,
    sun_part: f32,
    lamps_sum: f32,
    learned: f32,
    most: f32,
    sky: u32,
    caustics: u32,
    cut: u32,
    white: f32,
    any_quick: u32,
    sun_quick: u32,
    sunny: f32,
    sun_most: Bands,
    sun_now: Bands,
    sun_was: Bands,
    fire: u32,
    fire_quick: u32,
    fire_was: f32,
    arrived: u32,
    /// One picture ago, two pictures ago and so on.
    since: [Since; AGO],
}

const _: () = assert!(size_of::<Settings>() == 304 + 16 * AGO);

/// Fog has cells that a picture only wants now and then. They have to know how the light changed since they last knew it,
/// and get lost after 120 pictures.
const AGO: usize = 128;

/// Metres from one picture to the next. Nothing flies that fast, so the eye is somewhere else.
const JUMP: f32 = 2.0;

/// `Since` in `live.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct Since {
    sky: f32,
    sun: f32,
    photons: f32,
    stays: f32,
}

fn since(before: &Level, now: &Level) -> Since {
    let gain = |before: f32, now: f32| {
        if before > 0.0 {
            (now / before).min(1e4)
        } else {
            1.0
        }
    };
    // What wasn't there before is new, and so is light from another place in the sky.
    let whole = if now.whole > before.whole {
        before.whole / now.whole
    } else {
        1.0
    };
    let elsewhere = libm::exp(-4.0 * (now.shifted - before.shifted)) as f32;
    Since {
        sky: gain(before.sky, now.sky),
        sun: gain(before.sun, now.sun),
        photons: libm::exp(now.sunnier - before.sunnier) as f32,
        stays: whole * elsewhere,
    }
}

/// The bindings of the keys of cells, and of their copy.
const KEYS: u32 = 21;
const OLD_KEYS: u32 = 26;
/// The binding of what photons bring to cells.
const CATCHES: u32 = 27;
/// The binding of what rays have found.
const FOUNDS: u32 = 22;
/// What panes let through and mirror, for `see` and `shade`.
const PANES: u32 = 29;
/// The bytes of a `Pane`.
const PANE: u32 = 64;

/// What photons use of the bindings in `live.wgsl` and `live_guide.wgsl`.
const PHOTONS: [u32; 9] = [0, 2, 3, 5, 6, 14, OLD_KEYS, CATCHES, SPOTS];
/// And only they: photons on their way, and how many there are.
const TRAVELLERS: u32 = 23;
const TRAVELS: u32 = 24;

/// The steps of a picture, in their order.
const STEPS: [&str; 8] = [
    "plan", "see", "haze", "gather", "photons", "settle", "shade", "learn",
];

/// Lights what an eye sees with photons, a new picture at a time.
///
/// It follows light in both directions. Photons go out from the lamps and the Sun, and bring light to
/// the surfaces that matter for the picture, over as many others as it takes. From each pixel, a ray
/// finds out where its light comes from, and looks up how many photons fell there. The pictures have
/// noise, because the light has: give them to a denoiser, such as `ferron-denoise`.
///
/// ```no_run
/// # use ferron_light::{Effort, Eye, Live, Stage, Way, World, glam::Vec3};
/// # fn game(gpu: &ferron_gpu::GpuContext, mut world: World) -> Result<(), ferron_light::LightError> {
/// let mut stage = Stage::new(gpu, &mut world, Way::Tree)?;
/// let mut live = Live::new(gpu, &stage, [960, 540], Effort::default())?;
/// loop {
///     // Move things in the world, then:
///     let eye = Eye::towards(Vec3::new(0.0, 1.7, 3.0), Vec3::Y);
///     let mut encoder = gpu.device.create_command_encoder(&Default::default());
///     stage.update(gpu, &mut encoder, &mut world)?;
///     live.encode(gpu, &mut encoder, &stage, eye, [0.5; 2], 1.0 / 500.0)?;
///     // Clean `live.light()` with a denoiser and show it.
///     gpu.queue.submit(Some(encoder.finish()));
/// }
/// # }
/// ```
pub struct Live {
    size: [u32; 2],
    effort: Effort,
    seed: u32,
    frame: u32,
    before: Option<(Eye, [Vec3; 3])>,
    /// Updates of the stage that the last picture had seen.
    updates: Option<u64>,
    /// What `Stage::turns` said, and pictures since then.
    calm: (u64, u32),
    /// The picture in which the eye came here from elsewhere, or the sky became another one.
    arrived: u32,
    /// How bright the sky was in the last pictures, the latest one first.
    levels: [Level; AGO],
    /// Of the stage, for which the pipelines are.
    version: u32,
    source: String,
    pipelines: Pipelines,
    /// Those that another thread makes.
    making: Option<Making>,
    waits: bool,
    /// Whether new pipelines came after what they are for.
    late: bool,
    layouts: Layouts,
    buffers: Buffers,
    textures: Textures,
    groups: Groups,
    sum: PrefixSum,
    timers: Option<GpuTimers>,
    news: News,
    /// Whether there was haze, and with it room for all veils.
    hazy: bool,
    stamps: Later<u64>,
    wanted: Later<u32>,
}

/// What the graphics card has said about a recent picture.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct News {
    /// Milliseconds that each step took, once [`Live::measure`] was called and the device has a clock.
    pub times: Vec<(&'static str, f64)>,
    /// Cells that the picture wanted.
    pub cells: u32,
}

#[derive(Clone)]
struct Layouts {
    /// For most steps, those with guides, rays, the number of those, photons, what one sees, haze, the number of
    /// groups, what cells learn, and the last one.
    plain: wgpu::BindGroupLayout,
    guided: wgpu::BindGroupLayout,
    gather: wgpu::BindGroupLayout,
    count_rays: wgpu::BindGroupLayout,
    photons: wgpu::BindGroupLayout,
    count_travellers: wgpu::BindGroupLayout,
    see: wgpu::BindGroupLayout,
    haze: wgpu::BindGroupLayout,
    count: wgpu::BindGroupLayout,
    settle: wgpu::BindGroupLayout,
    shade: wgpu::BindGroupLayout,
}

struct Pipelines {
    /// Whether they see haze.
    hazy: bool,
    learn: wgpu::ComputePipeline,
    add_up: wgpu::ComputePipeline,
    decide: wgpu::ComputePipeline,
    see: wgpu::ComputePipeline,
    count_glass: wgpu::ComputePipeline,
    see_on: wgpu::ComputePipeline,
    count_unlikely: wgpu::ComputePipeline,
    see_likely: wgpu::ComputePipeline,
    find_glows: wgpu::ComputePipeline,
    haze: wgpu::ComputePipeline,
    haze_cells: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    bounce: wgpu::ComputePipeline,
    count_rays: wgpu::ComputePipeline,
    ask: wgpu::ComputePipeline,
    go_on: wgpu::ComputePipeline,
    rest: wgpu::ComputePipeline,
    count_in_air: wgpu::ComputePipeline,
    in_air: wgpu::ComputePipeline,
    count: wgpu::ComputePipeline,
    photons: wgpu::ComputePipeline,
    count_travellers: wgpu::ComputePipeline,
    count_late: wgpu::ComputePipeline,
    travel: wgpu::ComputePipeline,
    arrive: wgpu::ComputePipeline,
    flush: wgpu::ComputePipeline,
    choose: wgpu::ComputePipeline,
    count_walls: wgpu::ComputePipeline,
    walls: wgpu::ComputePipeline,
    probe: wgpu::ComputePipeline,
    count_new: wgpu::ComputePipeline,
    probe_new: wgpu::ComputePipeline,
    count_jobs: wgpu::ComputePipeline,
    look_up: wgpu::ComputePipeline,
    settle: wgpu::ComputePipeline,
    shade: wgpu::ComputePipeline,
    blur: wgpu::ComputePipeline,
    find_guides: wgpu::ComputePipeline,
    count_guides: wgpu::ComputePipeline,
    teach: wgpu::ComputePipeline,
    teach_lamps: wgpu::ComputePipeline,
    teach_spots: wgpu::ComputePipeline,
    sweep: wgpu::ComputePipeline,
}

struct Buffers {
    settings: wgpu::Buffer,
    pixels: wgpu::Buffer,
    /// Only one until there is haze.
    veils: [wgpu::Buffer; 2],
    panes: wgpu::Buffer,
    founds: wgpu::Buffer,
    flights: wgpu::Buffer,
    questions: wgpu::Buffer,
    lists: wgpu::Buffer,
    travellers: wgpu::Buffer,
    travels: wgpu::Buffer,
    keys: wgpu::Buffer,
    old_keys: wgpu::Buffer,
    catches: wgpu::Buffer,
    cells: wgpu::Buffer,
    notes: wgpu::Buffer,
    wanted: wgpu::Buffer,
    plan: wgpu::Buffer,
    scores: wgpu::Buffer,
    known: wgpu::Buffer,
    guides: wgpu::Buffer,
    spots: wgpu::Buffer,
    groups: wgpu::Buffer,
    finds: wgpu::Buffer,
    jobs: wgpu::Buffer,
}

struct Textures {
    light: wgpu::Texture,
    diffuse: wgpu::Texture,
    specular: wgpu::Texture,
    normal: wgpu::Texture,
    motion: wgpu::Texture,
    image: wgpu::Texture,
}

struct Groups {
    plain: wgpu::BindGroup,
    guided: wgpu::BindGroup,
    gather: wgpu::BindGroup,
    count_rays: wgpu::BindGroup,
    photons: wgpu::BindGroup,
    count_travellers: wgpu::BindGroup,
    see: wgpu::BindGroup,
    haze: wgpu::BindGroup,
    count: wgpu::BindGroup,
    settle: wgpu::BindGroup,
    shade: wgpu::BindGroup,
}

/// What the shaders of all steps begin with.
fn source(stage: &Stage) -> String {
    stage.source()
        + include_str!("shaders/live.wgsl")
        + include_str!("shaders/live_guide.wgsl")
        + include_str!("shaders/live_haze.wgsl")
        + include_str!("shaders/live_walls.wgsl")
        + include_str!("shaders/live_shares.wgsl")
}

impl Layouts {
    fn new(gpu: &GpuContext) -> Self {
        use wgpu::TextureFormat::{Rgba16Float, Rgba32Float};
        let shared: Vec<_> = std::iter::once((0, Kind::Uniform))
            .chain((1..8).map(|i| (i, Kind::Write)))
            .collect();
        let with = |more: &[(u32, Kind)]| {
            let mut kinds = shared.clone();
            kinds.extend(more);
            layout(gpu, "light-live", &kinds)
        };
        // These don't need to know how photons are planned.
        let guided = |more: &[(u32, Kind)]| {
            let mut kinds = shared[..5].to_vec();
            kinds.extend([
                (14, Kind::Write),
                (SPOTS, Kind::Write),
                (KEYS, Kind::Write),
                (OLD_KEYS, Kind::Read),
            ]);
            kinds.extend(more);
            layout(gpu, "light-guided", &kinds)
        };
        Self {
            plain: with(&[KEYS, CATCHES].map(|i| (i, Kind::Write))),
            guided: guided(&[]),
            gather: guided(&[16, 17, 18, FOUNDS].map(|i| (i, Kind::Write))),
            count_rays: layout(
                gpu,
                "light-count-rays",
                &[(0, Kind::Uniform), (12, Kind::Write), (18, Kind::Write)],
            ),
            photons: layout(
                gpu,
                "light-photons",
                &PHOTONS
                    .iter()
                    .chain(&[TRAVELLERS, TRAVELS])
                    .map(|i| {
                        let kind = match *i {
                            0 => Kind::Uniform,
                            OLD_KEYS => Kind::Read,
                            _ => Kind::Write,
                        };
                        (*i, kind)
                    })
                    .collect::<Vec<_>>(),
            ),
            count_travellers: layout(
                gpu,
                "light-count-travellers",
                &[12, TRAVELLERS, TRAVELS].map(|i| (i, Kind::Write)),
            ),
            see: with(&[
                (8, Kind::Picture(Rgba16Float)),
                (9, Kind::Picture(Rgba16Float)),
                (10, Kind::Picture(Rgba16Float)),
                (11, Kind::Picture(Rgba32Float)),
                (15, Kind::Write),
                (GLOWS, Kind::Write),
                (18, Kind::Write),
                (PANES, Kind::Write),
                (OLD_KEYS, Kind::Read),
            ]),
            haze: guided(&[(15, Kind::Write), (GLOWS, Kind::Write)]),
            count: with(&[(12, Kind::Write)]),
            settle: guided(&[19, 20, CATCHES].map(|i| (i, Kind::Write))),
            shade: guided(&[
                (13, Kind::Picture(Rgba32Float)),
                (15, Kind::Write),
                (GLOWS, Kind::Write),
                (FOUNDS, Kind::Write),
                (PANES, Kind::Write),
                (11, Kind::Picture(Rgba32Float)),
                (30, Kind::Picture(Rgba16Float)),
            ]),
        }
    }
}

impl Pipelines {
    /// Drivers take long for shaders with many rays, but they can translate several side by side.
    fn new(gpu: &GpuContext, world: &WorldLayouts, source: &str, layouts: &Layouts) -> Self {
        let make = |layout, name: &'static str, own: &str, entry: &'static str| {
            let module = gpu.shader(name, &(source.to_owned() + own));
            world.pipeline(gpu, layout, &module, entry)
        };
        let plan = include_str!("shaders/live_plan.wgsl");
        let settle = include_str!("shaders/live_settle.wgsl");
        std::thread::scope(|scope| {
            let (plain, guided) = (&layouts.plain, &layouts.guided);
            let lists = include_str!("shaders/live_lists.wgsl");
            let own = include_str!("shaders/live_see.wgsl");
            let sees = gpu.shader("light-see", &(source.to_owned() + lists + own));
            let [see, see_on, see_likely] = ["see", "see_on", "see_likely"].map(|entry| {
                let sees = sees.clone();
                scope.spawn(move || world.pipeline(gpu, &layouts.see, &sees, entry))
            });
            let [count_glass, count_unlikely] = ["count_glass", "count_unlikely"]
                .map(|entry| world.pipeline(gpu, &layouts.count_rays, &sees, entry));
            let told = include_str!("shaders/live_told.wgsl");
            let own = include_str!("shaders/live_veil.wgsl");
            let hazes = gpu.shader("light-haze", &(source.to_owned() + told + own));
            let [find_glows, haze, haze_cells] =
                ["find_glows", "haze", "haze_cells"].map(|entry| {
                    let hazes = hazes.clone();
                    scope.spawn(move || world.pipeline(gpu, &layouts.haze, &hazes, entry))
                });
            let own = include_str!("shaders/live_gather.wgsl");
            let gathers = gpu.shader("light-gather", &(source.to_owned() + lists + own));
            let [gather, bounce, ask, go_on, rest, in_air] =
                ["gather", "bounce", "ask", "go_on", "rest", "in_air"].map(|entry| {
                    let gathers = gathers.clone();
                    scope.spawn(move || world.pipeline(gpu, &layouts.gather, &gathers, entry))
                });
            let [count_rays, count_in_air] = ["count_rays", "count_in_air"]
                .map(|entry| world.pipeline(gpu, &layouts.count_rays, &gathers, entry));
            let own = include_str!("shaders/live_photons.wgsl");
            let flown = gpu.shader("light-photons", &(source.to_owned() + own));
            let [photons, travel, arrive] = ["photons", "travel", "arrive"].map(|entry| {
                let flown = flown.clone();
                scope.spawn(move || world.pipeline(gpu, &layouts.photons, &flown, entry))
            });
            let [count_travellers, count_late] = ["count_travellers", "count_late"]
                .map(|entry| world.pipeline(gpu, &layouts.count_travellers, &flown, entry));
            let settles = gpu.shader("light-settle", &(source.to_owned() + settle));
            let [probe, probe_new, look_up, settled] = ["probe", "probe_new", "look_up", "settle"]
                .map(|entry| {
                    let settles = settles.clone();
                    scope.spawn(move || world.pipeline(gpu, &layouts.settle, &settles, entry))
                });
            let walls = scope.spawn(move || make(guided, "light-walls", settle, "look_for_walls"));
            let shade = scope.spawn(move || {
                let own = include_str!("shaders/live_shade.wgsl");
                let shade = make(&layouts.shade, "light-shade", own, "shade");
                (shade, make(&layouts.shade, "light-blur", own, "blur"))
            });
            let teach = &(told.to_owned() + include_str!("shaders/live_teach.wgsl"));
            let find_guides = make(guided, "light-find-guides", teach, "find_guides");
            let count_guides = make(&layouts.count, "light-count-guides", teach, "count_guides");
            let teach_lamps = make(guided, "light-teach-lamps", teach, "teach_lamps");
            let teach_spots = make(guided, "light-teach-spots", teach, "teach_spots");
            let teach = make(guided, "light-teach", teach, "teach");
            let learn = make(plain, "light-learn", plan, "learn");
            let add_up = make(plain, "light-add-up", plan, "add_up");
            let decide = make(plain, "light-decide", plan, "decide");
            let sweep = make(plain, "light-sweep", settle, "sweep");
            let count = make(&layouts.count, "light-count", settle, "count_wanted");
            let choose = make(plain, "light-choose", settle, "choose");
            let flush = make(plain, "light-flush", settle, "flush");
            let count_walls = make(&layouts.count, "light-count-walls", settle, "count_walls");
            let count_new = make(&layouts.count, "light-count-new", settle, "count_new");
            let count_jobs = make(&layouts.count, "light-count-jobs", settle, "count_jobs");
            let done = |thread: std::thread::ScopedJoinHandle<'_, _>| {
                thread.join().expect("it only makes a pipeline")
            };
            let (shade, blur) = shade.join().expect("it only makes pipelines");
            Self {
                hazy: world.haze,
                learn,
                add_up,
                decide,
                see: done(see),
                count_glass,
                see_on: done(see_on),
                count_unlikely,
                see_likely: done(see_likely),
                find_glows: done(find_glows),
                haze: done(haze),
                haze_cells: done(haze_cells),
                gather: done(gather),
                bounce: done(bounce),
                count_rays,
                ask: done(ask),
                go_on: done(go_on),
                rest: done(rest),
                count_in_air,
                in_air: done(in_air),
                count,
                photons: done(photons),
                count_travellers,
                count_late,
                travel: done(travel),
                arrive: done(arrive),
                flush,
                choose,
                count_walls,
                walls: done(walls),
                probe: done(probe),
                count_new,
                probe_new: done(probe_new),
                count_jobs,
                look_up: done(look_up),
                settle: done(settled),
                shade,
                blur,
                find_guides,
                count_guides,
                teach,
                teach_lamps,
                teach_spots,
                sweep,
            }
        })
    }
}

/// Pipelines at work.
struct Making {
    source: String,
    /// Only [`Making::take`] and the end of this take it out.
    thread: Option<JoinHandle<Pipelines>>,
}

impl Making {
    fn new(gpu: &GpuContext, stage: &Stage, source: String, layouts: &Layouts) -> Self {
        let (gpu, world) = (gpu.clone(), stage.layouts().clone());
        let (from, layouts) = (source.clone(), layouts.clone());
        let work = move || Pipelines::new(&gpu, &world, &from, &layouts);
        Self {
            source,
            thread: Some(std::thread::spawn(work)),
        }
    }

    fn is_done(&self) -> bool {
        self.thread.as_ref().is_none_or(JoinHandle::is_finished)
    }

    fn take(mut self) -> (String, Pipelines) {
        let thread = self.thread.take().expect("only this takes it");
        let made = thread.join().expect("it only makes pipelines");
        (std::mem::take(&mut self.source), made)
    }
}

impl Drop for Making {
    /// The driver must not be busy when a program ends.
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            // If it failed, nobody wants to know any more.
            let _ = thread.join();
        }
    }
}

impl Buffers {
    fn storage(
        gpu: &GpuContext,
        label: &str,
        bytes: u64,
        more: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC
                | more,
            mapped_at_creation: false,
        })
    }

    fn pixels(gpu: &GpuContext, size: [u32; 2]) -> wgpu::Buffer {
        let count = u64::from(size[0]) * u64::from(size[1]);
        let none = wgpu::BufferUsages::empty();
        Self::storage(gpu, "light-pixels", count * u64::from(PIXEL), none)
    }

    fn veils(gpu: &GpuContext, size: [u32; 2], hazy: bool) -> [wgpu::Buffer; 2] {
        let count = if hazy {
            u64::from(size[0]) * u64::from(size[1])
        } else {
            1
        };
        let none = wgpu::BufferUsages::empty();
        [("light-veils", VEIL), ("light-glows", GLOW)]
            .map(|(label, bytes)| Self::storage(gpu, label, count * u64::from(bytes), none))
    }

    /// For each pixel and for each block of 8x8 of them.
    fn panes_bytes([width, height]: [u32; 2]) -> u64 {
        let pixels = u64::from(width) * u64::from(height);
        let blocks = u64::from(width.div_ceil(8)) * u64::from(height.div_ceil(8));
        (pixels + blocks) * u64::from(PANE)
    }

    fn panes(gpu: &GpuContext, size: [u32; 2]) -> wgpu::Buffer {
        let none = wgpu::BufferUsages::empty();
        Self::storage(gpu, "light-panes", Self::panes_bytes(size), none)
    }

    /// What rays need on their way from each pixel.
    fn rays(gpu: &GpuContext, size: [u32; 2]) -> [wgpu::Buffer; 4] {
        let count = u64::from(size[0]) * u64::from(size[1]);
        let none = wgpu::BufferUsages::empty();
        [
            ("light-founds", count * u64::from(FOUND)),
            ("light-flights", count * u64::from(FLIGHT)),
            ("light-questions", count * u64::from(ASKED)),
            ("light-lists", (4 * count + u64::from(LISTS)) * 4),
        ]
        .map(|(label, bytes)| Self::storage(gpu, label, bytes, none))
    }

    fn new(gpu: &GpuContext, size: [u32; 2], cells: u32, photons: u32, hazy: bool) -> Self {
        let [founds, flights, questions, lists] = Self::rays(gpu, size);
        let storage = |label, bytes, more| Self::storage(gpu, label, bytes, more);
        let none = wgpu::BufferUsages::empty();
        let bins = u64::from(MOST_SHINERS * SHINER_BINS + SUN_BINS + FIRE_BINS);
        let keys = u64::from(cells + cells / SLOTS + 2 * GUIDES) * 4;
        Self {
            settings: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("light-live"),
                size: size_of::<Settings>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            pixels: Self::pixels(gpu, size),
            veils: Self::veils(gpu, size, hazy),
            panes: Self::panes(gpu, size),
            founds,
            flights,
            questions,
            lists,
            travellers: storage(
                "light-travellers",
                2 * u64::from(photons.clamp(1 << 10, MOST_TRAVELLERS) * 3) * u64::from(TRAVELLER),
                none,
            ),
            travels: storage("light-travels", 24, none),
            keys: storage("light-keys", keys, none),
            old_keys: storage("light-old-keys", keys, none),
            cells: storage("light-cells", u64::from(cells) * u64::from(CELL), none),
            catches: storage("light-catches", u64::from(cells) * u64::from(CATCH), none),
            notes: storage("light-notes", u64::from(cells) * u64::from(NOTE), none),
            wanted: storage(
                "light-wanted",
                (u64::from(cells) + 3) * 16 + u64::from(GUIDES) * 4,
                none,
            ),
            plan: storage("light-plan", (bins + 1) * 4, none),
            scores: storage("light-scores", bins * 4, none),
            known: storage("light-known", (bins + 1 + bins.div_ceil(256)) * 4, none),
            guides: storage(
                "light-guides",
                u64::from(GUIDES + TILES[0] * TILES[1]) * u64::from(GUIDE),
                none,
            ),
            spots: storage(
                "light-spots",
                u64::from(GUIDES) * u64::from(SPOT_LIST),
                none,
            ),
            groups: storage("light-groups", 60, wgpu::BufferUsages::INDIRECT),
            finds: storage("light-finds", u64::from(cells) * u64::from(FIND), none),
            jobs: storage(
                "light-jobs",
                u64::from(cells.min(JOBS)) * u64::from(JOB),
                none,
            ),
        }
    }

    fn shared(&self) -> Vec<wgpu::BindGroupEntry<'_>> {
        let all = [
            &self.settings,
            &self.pixels,
            &self.cells,
            &self.notes,
            &self.wanted,
            &self.plan,
            &self.scores,
            &self.known,
        ];
        (0..)
            .zip(all)
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect()
    }
}

impl Textures {
    fn new(gpu: &GpuContext, [width, height]: [u32; 2]) -> Self {
        use wgpu::TextureFormat::{Rgba16Float, Rgba32Float};
        let make = |label, format| {
            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        Self {
            light: make("light-light", Rgba32Float),
            diffuse: make("light-diffuse", Rgba16Float),
            specular: make("light-specular", Rgba16Float),
            normal: make("light-normal", Rgba16Float),
            motion: make("light-motion", Rgba32Float),
            image: make("light-image", Rgba16Float),
        }
    }
}

impl Groups {
    fn new(gpu: &GpuContext, layouts: &Layouts, buffers: &Buffers, textures: &Textures) -> Self {
        let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let pictures = [
            (8, view(&textures.diffuse)),
            (9, view(&textures.specular)),
            (10, view(&textures.normal)),
            (11, view(&textures.motion)),
        ];
        let light = [
            (11, view(&textures.motion)),
            (13, view(&textures.light)),
            (30, view(&textures.image)),
        ];
        let keys =
            [(KEYS, &buffers.keys), (OLD_KEYS, &buffers.old_keys)].map(|(binding, buffer)| {
                wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                }
            });
        let make = |layout, count, more: Vec<wgpu::BindGroupEntry<'_>>| {
            let mut entries = buffers.shared();
            entries.truncate(count);
            // Steps with guides also look for cells.
            if more.iter().any(|entry| entry.binding == 14) {
                entries.extend(keys.clone());
            }
            entries.extend(more);
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("light-live"),
                layout,
                entries: &entries,
            })
        };
        fn entries(views: &[(u32, wgpu::TextureView)]) -> Vec<wgpu::BindGroupEntry<'_>> {
            views
                .iter()
                .map(|(binding, view)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: wgpu::BindingResource::TextureView(view),
                })
                .collect()
        }
        let guides = wgpu::BindGroupEntry {
            binding: 14,
            resource: buffers.guides.as_entire_binding(),
        };
        let spots = wgpu::BindGroupEntry {
            binding: SPOTS,
            resource: buffers.spots.as_entire_binding(),
        };
        let catches = wgpu::BindGroupEntry {
            binding: CATCHES,
            resource: buffers.catches.as_entire_binding(),
        };
        let veils = [(15, &buffers.veils[0]), (GLOWS, &buffers.veils[1])]
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .to_vec();
        let panes = wgpu::BindGroupEntry {
            binding: PANES,
            resource: buffers.panes.as_entire_binding(),
        };
        let groups = wgpu::BindGroupEntry {
            binding: 12,
            resource: buffers.groups.as_entire_binding(),
        };
        let rays = [
            (16, &buffers.flights),
            (17, &buffers.questions),
            (18, &buffers.lists),
            (FOUNDS, &buffers.founds),
        ]
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .to_vec();
        let travels = [
            (TRAVELLERS, &buffers.travellers),
            (TRAVELS, &buffers.travels),
        ]
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        });
        let settle = [(19, &buffers.finds), (20, &buffers.jobs)]
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .to_vec();
        Self {
            plain: make(&layouts.plain, 8, vec![keys[0].clone(), catches.clone()]),
            guided: make(&layouts.guided, 5, vec![guides.clone(), spots.clone()]),
            gather: make(
                &layouts.gather,
                5,
                [vec![guides.clone(), spots.clone()], rays.clone()].concat(),
            ),
            count_rays: make(
                &layouts.count_rays,
                1,
                vec![groups.clone(), rays[2].clone()],
            ),
            photons: gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("light-photons"),
                layout: &layouts.photons,
                entries: &buffers
                    .shared()
                    .into_iter()
                    .chain([
                        guides.clone(),
                        spots.clone(),
                        keys[1].clone(),
                        catches.clone(),
                    ])
                    .filter(|entry| PHOTONS.contains(&entry.binding))
                    .chain(travels.clone())
                    .collect::<Vec<_>>(),
            }),
            count_travellers: gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("light-count-travellers"),
                layout: &layouts.count_travellers,
                entries: &[groups.clone(), travels[0].clone(), travels[1].clone()],
            }),
            see: make(
                &layouts.see,
                8,
                [
                    entries(&pictures),
                    veils.clone(),
                    vec![rays[2].clone(), panes.clone(), keys[1].clone()],
                ]
                .concat(),
            ),
            haze: make(
                &layouts.haze,
                5,
                [vec![guides.clone(), spots.clone()], veils.clone()].concat(),
            ),
            count: make(&layouts.count, 8, vec![groups]),
            settle: make(
                &layouts.settle,
                5,
                [vec![guides.clone(), spots.clone(), catches], settle].concat(),
            ),
            shade: make(
                &layouts.shade,
                5,
                [
                    entries(&light),
                    veils,
                    vec![guides, spots, rays[3].clone(), panes],
                ]
                .concat(),
            ),
        }
    }
}

impl Live {
    /// What a device needs for pictures of this size.
    pub fn required_limits(size: [u32; 2], effort: &Effort) -> wgpu::Limits {
        let pixels = u64::from(size[0]) * u64::from(size[1]) * u64::from(PIXEL);
        let cells = u64::from(effort.cells.min(MOST_CELLS).next_power_of_two()) * u64::from(NOTE);
        let limits = Stage::required_limits();
        let largest = pixels
            .max(Buffers::panes_bytes(size))
            .max(cells)
            .max(limits.max_storage_buffer_binding_size);
        wgpu::Limits {
            max_storage_buffer_binding_size: largest,
            max_buffer_size: limits.max_buffer_size.max(largest),
            max_texture_dimension_2d: limits.max_texture_dimension_2d.max(size[0]).max(size[1]),
            ..limits
        }
    }

    /// Prepare for pictures with so many pixels.
    ///
    /// # Errors
    ///
    /// If the device has lower limits than [`Live::required_limits`].
    pub fn new(
        gpu: &GpuContext,
        stage: &Stage,
        size: [u32; 2],
        effort: Effort,
    ) -> Result<Self, LightError> {
        let size = size.map(|side| side.max(1));
        gpu.require_limits(&Self::required_limits(size, &effort))?;
        let cells = effort
            .cells
            .min(MOST_CELLS)
            .next_power_of_two()
            .max(1 << 10);
        let layouts = Layouts::new(gpu);
        let source = source(stage);
        let pipelines = Pipelines::new(gpu, stage.layouts(), &source, &layouts);
        let hazy = stage.hazy();
        let buffers = Buffers::new(gpu, size, cells, effort.photons, hazy);
        let textures = Textures::new(gpu, size);
        let groups = Groups::new(gpu, &layouts, &buffers, &textures);
        Ok(Self {
            size,
            effort: Effort { cells, ..effort },
            seed: 0,
            frame: 0,
            before: None,
            updates: None,
            calm: (0, 0),
            arrived: 0,
            levels: [stage.level(); AGO],
            version: stage.version(),
            source,
            pipelines,
            making: None,
            waits: true,
            late: false,
            layouts,
            sum: PrefixSum::new(gpu, &buffers.plan, 1),
            buffers,
            textures,
            groups,
            timers: None,
            news: News::default(),
            stamps: Later::new(),
            wanted: Later::new(),
            hazy,
        })
    }

    /// Make pictures with another number of pixels from now on. What the cells know stays, so nothing has to
    /// be learned again.
    ///
    /// # Errors
    ///
    /// If the device has lower limits than [`Live::required_limits`].
    pub fn resize(&mut self, gpu: &GpuContext, size: [u32; 2]) -> Result<(), LightError> {
        let size = size.map(|side| side.max(1));
        if size == self.size {
            return Ok(());
        }
        gpu.require_limits(&Self::required_limits(size, &self.effort))?;
        self.buffers.pixels = Buffers::pixels(gpu, size);
        self.buffers.veils = Buffers::veils(gpu, size, self.hazy);
        self.buffers.panes = Buffers::panes(gpu, size);
        [
            self.buffers.founds,
            self.buffers.flights,
            self.buffers.questions,
            self.buffers.lists,
        ] = Buffers::rays(gpu, size);
        self.textures = Textures::new(gpu, size);
        self.groups = Groups::new(gpu, &self.layouts, &self.buffers, &self.textures);
        self.size = size;
        // The pixels of the picture before are gone.
        self.before = None;
        Ok(())
    }

    /// Start of the random numbers.
    pub fn set_seed(&mut self, seed: u32) {
        self.seed = seed;
    }

    /// Change how much work to do. The number of cells stays.
    pub fn set_effort(&mut self, effort: Effort) {
        let cells = self.effort.cells;
        self.effort = Effort { cells, ..effort };
    }

    /// Whether pictures wait for shaders when something comes into the world that they were made without, such
    /// as the first haze or velvet. They do unless this says otherwise, so that the same pictures come out each
    /// time. But drivers take seconds for shaders that a device has never seen. A game goes on without: things
    /// look as if they had nothing special until another thread has the shaders ready.
    pub fn set_waits(&mut self, waits: bool) {
        self.waits = waits;
    }

    /// Whether another thread is making shaders for something new.
    pub fn is_making(&self) -> bool {
        self.making.is_some()
    }

    fn bring_pipelines(&mut self, gpu: &GpuContext, stage: &Stage) {
        self.late = false;
        self.take_pipelines();
        if self.version != stage.version() && self.making.is_none() {
            self.version = stage.version();
            let source = source(stage);
            if source != self.source {
                self.making = Some(Making::new(gpu, stage, source, &self.layouts));
                self.take_pipelines();
            }
        }
    }

    fn take_pipelines(&mut self) {
        if let Some(making) = self.making.take_if(|m| self.waits || m.is_done()) {
            (self.source, self.pipelines) = making.take();
            self.late = !self.waits;
        }
    }

    /// Record the next picture. `jitter` says where in each pixel to look, from `[0, 0]` for the upper
    /// left to `[1, 1]`: use another place in each picture, and tell the denoiser. `exposure` times the
    /// luminance in cd/m² is about 1 for what should look white.
    ///
    /// # Errors
    ///
    /// If the stage was made anew and the device can't take it.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        stage: &Stage,
        eye: Eye,
        jitter: [f32; 2],
        exposure: f32,
    ) -> Result<(), LightError> {
        self.bring_pipelines(gpu, stage);
        self.calm = match self.calm {
            (turns, calm) if turns == stage.turns() && !self.late => {
                (turns, calm.saturating_add(1))
            }
            _ => (stage.turns(), 0),
        };
        let hazy = stage.hazy() && self.pipelines.hazy;
        if hazy && !self.hazy {
            self.hazy = true;
            self.buffers.veils = Buffers::veils(gpu, self.size, true);
            self.groups = Groups::new(gpu, &self.layouts, &self.buffers, &self.textures);
        }
        let shiners = (stage.shiners().len() as u32).min(MOST_SHINERS);
        let fire = if stage.fire().is_some() { FIRE_BINS } else { 0 };
        let bins = shiners * SHINER_BINS + SUN_BINS + fire;
        let mut settings = self.settings(stage, eye, jitter, exposure, shiners, bins);
        if settings.old_eye.distance(eye.at) > JUMP || settings.cut & SKY_CHANGED != 0 {
            self.arrived = self.frame;
            settings.arrived = self.frame;
        }
        gpu.record_write(encoder, &self.buffers.settings, &[settings]);
        encoder.clear_buffer(&self.buffers.wanted, 0, Some(4));
        encoder.clear_buffer(&self.buffers.lists, 0, Some(u64::from(LISTS) * 4));
        // Photons on their way belong to the lamps of the last picture.
        let anew = settings.cut != 0 || self.frame == 0;
        if anew {
            encoder.clear_buffer(&self.buffers.travels, 0, Some(8));
        }
        self.sum.rebind(gpu, &self.buffers.plan, bins + 1);
        let copy_keys = |encoder: &mut wgpu::CommandEncoder| {
            encoder.copy_buffer_to_buffer(&self.buffers.keys, 0, &self.buffers.old_keys, 0, None);
        };
        copy_keys(encoder);

        let [width, height] = self.size;
        let (across, down) = (width.div_ceil(8), height.div_ceil(8));
        let made = &self.pipelines;
        let mut step = 0;
        let mut pass = |encoder: &mut wgpu::CommandEncoder,
                        group: &wgpu::BindGroup,
                        work: &mut dyn FnMut(&mut wgpu::ComputePass<'_>)| {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(STEPS[step]),
                timestamp_writes: self
                    .timers
                    .as_ref()
                    .map(|timers| timers.compute_writes(step as u32)),
            });
            pass.set_bind_group(2, group, &[]);
            stage.bind(&mut pass);
            work(&mut pass);
            step += 1;
        };
        pass(encoder, &self.groups.plain, &mut |pass| {
            pass.set_pipeline(&made.learn);
            pass.dispatch_workgroups(bins.div_ceil(256), 1, 1);
            pass.set_pipeline(&made.add_up);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&made.decide);
            pass.dispatch_workgroups((bins + 1).div_ceil(256), 1, 1);
            self.sum.encode(pass);
        });
        pass(encoder, &self.groups.see, &mut |pass| {
            pass.set_pipeline(&made.see);
            pass.dispatch_workgroups(across, down, 1);
            for (count, pipeline) in [
                (&made.count_glass, &made.see_on),
                (&made.count_unlikely, &made.see_likely),
            ] {
                pass.set_bind_group(2, &self.groups.count_rays, &[]);
                pass.set_pipeline(count);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_bind_group(2, &self.groups.see, &[]);
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups_indirect(&self.buffers.groups, 24);
            }
        });
        pass(encoder, &self.groups.haze, &mut |pass| {
            if hazy {
                if shiners > 0 {
                    pass.set_pipeline(&made.find_glows);
                    pass.dispatch_workgroups(
                        width.div_ceil(TILE).min(TILES[0]),
                        height.div_ceil(TILE).min(TILES[1]),
                        1,
                    );
                }
                pass.set_pipeline(&made.haze);
                pass.dispatch_workgroups(across, down, 1);
                pass.set_pipeline(&made.haze_cells);
                pass.dispatch_workgroups(across, down, 1);
            }
        });
        pass(encoder, &self.groups.gather, &mut |pass| {
            pass.set_pipeline(&made.gather);
            pass.dispatch_workgroups(across, down, 1);
            // The first round is for nearly all pixels.
            pass.set_pipeline(&made.bounce);
            let groups = (width * height).div_ceil(64);
            pass.dispatch_workgroups(groups.min(ROW), groups.div_ceil(ROW), 1);
            for round in 1..=ROUNDS {
                pass.set_bind_group(2, &self.groups.count_rays, &[]);
                pass.set_pipeline(&made.count_rays);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_bind_group(2, &self.groups.gather, &[]);
                pass.set_pipeline(&made.ask);
                pass.dispatch_workgroups_indirect(&self.buffers.groups, 36);
                let is_last = round == ROUNDS;
                pass.set_pipeline(if is_last { &made.rest } else { &made.go_on });
                pass.dispatch_workgroups_indirect(&self.buffers.groups, 24);
            }
            if hazy {
                pass.set_bind_group(2, &self.groups.count_rays, &[]);
                pass.set_pipeline(&made.count_in_air);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_bind_group(2, &self.groups.gather, &[]);
                pass.set_pipeline(&made.in_air);
                pass.dispatch_workgroups_indirect(&self.buffers.groups, 24);
            }
            pass.set_bind_group(2, &self.groups.count, &[]);
            pass.set_pipeline(&made.count);
            pass.dispatch_workgroups(1, 1, 1);
        });
        // Photons and cells look for those that this picture made, too.
        copy_keys(encoder);
        pass(encoder, &self.groups.photons, &mut |pass| {
            if settings.cut != 0 {
                pass.set_bind_group(2, &self.groups.plain, &[]);
                pass.set_pipeline(&made.flush);
                pass.dispatch_workgroups_indirect(&self.buffers.groups, 0);
                pass.set_bind_group(2, &self.groups.photons, &[]);
            }
            pass.set_pipeline(&made.photons);
            pass.dispatch_workgroups(self.photons().div_ceil(64), 1, 1);
            let mut follow = |count, pipeline| {
                pass.set_bind_group(2, &self.groups.count_travellers, &[]);
                pass.set_pipeline(count);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_bind_group(2, &self.groups.photons, &[]);
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups_indirect(&self.buffers.groups, 48);
            };
            follow(&made.count_travellers, &made.travel);
            if anew {
                follow(&made.count_late, &made.arrive);
            }
        });
        pass(encoder, &self.groups.plain, &mut |pass| {
            pass.set_pipeline(&made.choose);
            pass.dispatch_workgroups_indirect(&self.buffers.groups, 0);
            pass.set_bind_group(2, &self.groups.count, &[]);
            pass.set_pipeline(&made.count_walls);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_bind_group(2, &self.groups.guided, &[]);
            pass.set_pipeline(&made.walls);
            pass.dispatch_workgroups_indirect(&self.buffers.groups, 12);
            pass.set_bind_group(2, &self.groups.settle, &[]);
            pass.set_pipeline(&made.probe);
            pass.dispatch_workgroups_indirect(&self.buffers.groups, 0);
            for (count, work) in [
                (&made.count_new, &made.probe_new),
                (&made.count_jobs, &made.look_up),
            ] {
                pass.set_bind_group(2, &self.groups.count, &[]);
                pass.set_pipeline(count);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_bind_group(2, &self.groups.settle, &[]);
                pass.set_pipeline(work);
                pass.dispatch_workgroups_indirect(&self.buffers.groups, 12);
            }
            pass.set_pipeline(&made.settle);
            pass.dispatch_workgroups_indirect(&self.buffers.groups, 0);
        });
        pass(encoder, &self.groups.shade, &mut |pass| {
            pass.set_pipeline(&made.shade);
            pass.dispatch_workgroups(across, down, 1);
            if hazy {
                pass.set_pipeline(&made.blur);
                pass.dispatch_workgroups(across, down, 1);
            }
        });
        pass(encoder, &self.groups.plain, &mut |pass| {
            pass.set_pipeline(&made.sweep);
            pass.dispatch_workgroups(self.effort.cells.div_ceil(64), 1, 1);
            pass.set_bind_group(2, &self.groups.guided, &[]);
            pass.set_pipeline(&made.find_guides);
            pass.dispatch_workgroups(GUIDES / 256, 1, 1);
            pass.set_bind_group(2, &self.groups.count, &[]);
            pass.set_pipeline(&made.count_guides);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_bind_group(2, &self.groups.guided, &[]);
            for pipeline in [&made.teach, &made.teach_lamps, &made.teach_spots] {
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups_indirect(&self.buffers.groups, 12);
            }
        });
        if let Some(timers) = &self.timers {
            timers.resolve(encoder, 2 * STEPS.len() as u32);
            self.stamps
                .encode(gpu, encoder, timers.stamps(), 0, 2 * STEPS.len());
        }
        self.wanted.encode(gpu, encoder, &self.buffers.wanted, 0, 1);
        self.frame += 1;
        self.updates = Some(stage.updates());
        self.levels.rotate_right(1);
        self.levels[0] = stage.level();
        self.before = Some((eye, eye.axes(width as f32 / height as f32)));
        Ok(())
    }

    fn settings(
        &self,
        stage: &Stage,
        eye: Eye,
        jitter: [f32; 2],
        exposure: f32,
        shiners: u32,
        bins: u32,
    ) -> Settings {
        let shines = stage.sun_shines();
        let level = stage.level();
        let remember = self.effort.remember.clamp(1, 1 << 16);
        let [width, height] = self.size;
        let axes = eye.axes(width as f32 / height as f32);
        let (old, [old_right, old_up, old_ahead]) = self.before.unwrap_or((eye, axes));
        let [right, up, ahead] = axes;
        // The same as `guess` in `live_plan.wgsl`.
        let lamps_sum: f32 = stage.shiners()[..shiners as usize]
            .iter()
            .map(|shiner: &ShinerRow| {
                let away = shiner.middle.distance_squared(eye.at);
                shiner.light.luminance() / (1.0 + away / 20.0)
            })
            .sum();
        let sun = stage.sun();
        let fire = stage.fire();
        let shines_near = lamps_sum > 0.0 || fire.is_some();
        let share = if shines_near && sun.is_some() {
            0.5
        } else {
            1.0
        };
        let (sun_right, sun_up) = sun.unwrap_or(Vec3::Y).any_orthonormal_pair();
        let (middle, radius) = stage.ball();
        let spread = eye.spread(height);
        Settings {
            eye: eye.at,
            frame: self.frame,
            right,
            width,
            up,
            height,
            ahead,
            spread,
            old_eye: old.at,
            seed: self.seed,
            old_right,
            paths: self.photons(),
            old_up,
            bins,
            old_ahead,
            shiners,
            sun_right,
            coarse: self.effort.coarse,
            sun_up,
            fine: self.effort.fine * spread,
            middle,
            radius,
            jitter,
            unit: 1e-6 / exposure.max(1e-12),
            buckets: self.effort.cells / SLOTS - 1,
            lamps_share: if shines_near { share } else { 0.0 },
            sun_part: if sun.is_some() { share } else { 0.0 },
            lamps_sum: lamps_sum.max(1e-30),
            learned: self.effort.learned.clamp(0.0, 0.95),
            // Half of the time since something changed, so that light which came to rest replaces older one.
            most: (self.calm.1 / 2).clamp(remember, 4 * remember) as f32,
            sky: u32::from(stage.sky_light() > 0.0),
            caustics: u32::from(stage.bends()),
            // What changed once isn't new in the next picture.
            cut: if self.updates == Some(stage.updates()) {
                0
            } else {
                stage.changed()
            } | if self.late {
                // There may be another amount of light everywhere.
                SKY_CHANGED | LAMP_GONE
            } else {
                0
            },
            white: 1.0 / exposure.max(1e-12),
            any_quick: stage.any_quick(),
            sun_quick: shines.quick,
            sunny: level.sunny,
            sun_most: shines.most,
            sun_now: shines.now,
            sun_was: shines.was,
            fire: fire.is_some().into(),
            fire_quick: fire.map_or(0, |fire| fire.quick()),
            fire_was: fire.map_or(0.0, |fire| f32::from(u8::from(fire.had))),
            arrived: self.arrived,
            since: self.levels.map(|before| since(&before, &level)),
        }
    }

    /// Photons in a picture. A pass has no more groups than this.
    fn photons(&self) -> u32 {
        self.effort.photons.min(64 * 65_535)
    }

    /// Pixels.
    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    /// Pictures so far.
    pub fn frames(&self) -> u32 {
        self.frame
    }

    /// The light of each pixel in CIE X, Y and Z. Each part is 1 for white light with 1 cd/m². The alpha is the part
    /// of it that may be noise. The rest is there in every picture, such as that of a lamp or its image in a pane.
    pub fn light(&self) -> &wgpu::Texture {
        &self.textures.light
    }

    /// The colour of matte surfaces, for a denoiser, and in the last part 0 for what moves by itself and 1 for all else.
    pub fn diffuse(&self) -> &wgpu::Texture {
        &self.textures.diffuse
    }

    /// How much surfaces shine, for a denoiser.
    pub fn specular(&self) -> &wgpu::Texture {
        &self.textures.specular
    }

    /// The normals of surfaces and how rough they are, for a denoiser.
    pub fn normal(&self) -> &wgpu::Texture {
        &self.textures.normal
    }

    /// Where each place was in the picture before, for a denoiser.
    pub fn motion(&self) -> &wgpu::Texture {
        &self.textures.motion
    }

    /// The same for what panes mirror, which moves another way than what is behind them. Elsewhere, it is as in
    /// [`motion`](Self::motion). The third number is which part of the light around there is mirrored by a pane.
    pub fn mirrored_motion(&self) -> &wgpu::Texture {
        &self.textures.image
    }

    /// Measure how long each step takes, if the device can.
    pub fn measure(&mut self, gpu: &GpuContext) {
        self.timers = GpuTimers::with_passes(gpu, STEPS.len() as u32);
    }

    /// The steps of the last picture and their milliseconds. The work has to be submitted.
    ///
    /// # Errors
    ///
    /// If the device is lost.
    pub fn times(&self, gpu: &GpuContext) -> Result<Vec<(&'static str, f64)>, GpuError> {
        match &self.timers {
            Some(timers) => Ok(STEPS
                .into_iter()
                .zip(timers.read_pass_ms(gpu, STEPS.len())?)
                .collect()),
            None => Ok(vec![]),
        }
    }

    /// The last news from the graphics card, without waiting for it. Call it once for each picture, before
    /// [`Live::encode`]. If it is `patient`, it waits for the picture before.
    ///
    /// # Errors
    ///
    /// If the device is lost.
    pub fn news(&mut self, gpu: &GpuContext, patient: bool) -> Result<&News, GpuError> {
        if let Some(timers) = &self.timers
            && let Some(stamps) = self.stamps.take(gpu, patient)?
        {
            self.news.times = STEPS.into_iter().zip(timers.passes_ms(&stamps)).collect();
        }
        if let Some(cells) = self.wanted.take(gpu, patient)? {
            self.news.cells = cells[0];
        }
        Ok(&self.news)
    }

    /// Cells that the last picture wanted. The work has to be submitted.
    ///
    /// # Errors
    ///
    /// If the device is lost.
    pub fn cells(&self, gpu: &GpuContext) -> Result<u32, GpuError> {
        let count: Vec<u32> = ferron_gpu::read_buffer(gpu, &self.buffers.wanted, 1)?;
        Ok(count[0])
    }
}

#[cfg(test)]
mod tests {
    use glam::{Affine3A, Vec2};

    use super::*;
    use crate::{Bands, Matter, Mesh, Sky, Way, World};

    /// What a cell on a surface knows, from `Note` and `Cell` in `live.wgsl`, in all bands.
    struct Known {
        frames: f32,
        /// What all photons brought, and what one of them did.
        lamps: f32,
        one_photon: f32,
        /// How often photons landed on it.
        hits: f32,
        rays: f32,
        /// What all of its rays to the sky found, and what one of them did.
        sky: f32,
        one_ray: f32,
        /// The light that others see.
        light: f32,
    }

    /// The cells that the last picture wanted.
    fn known(gpu: &GpuContext, live: &Live) -> Vec<Known> {
        const NOTE: usize = 48;
        const CELL: usize = 8;
        let count = live.effort.cells as usize;
        let notes: Vec<u32> =
            ferron_gpu::read_buffer(gpu, &live.buffers.notes, count * NOTE).expect("it works");
        let cells: Vec<u32> =
            ferron_gpu::read_buffer(gpu, &live.buffers.cells, count * CELL).expect("it works");
        notes
            .as_chunks::<NOTE>()
            .0
            .iter()
            .zip(cells.as_chunks::<CELL>().0)
            .filter_map(|(note, cell)| {
                let number = |i: usize| f32::from_bits(note[i]);
                let in_the_air = note[24] == u32::MAX;
                let [area, frames, rays] = [26, 27, 28].map(number);
                if in_the_air || frames <= 0.0 || cell[6] + 1 != live.frames() {
                    return None;
                }
                // As `unpack_light` does it.
                let power = cell[2] >> 28 | (cell[3] >> 28) << 4;
                let parts = [cell[2], cell[2] >> 14, cell[3], cell[3] >> 14];
                let steps: u32 = parts.iter().map(|part| part & 0x3fff).sum();
                Some(Known {
                    frames,
                    lamps: (0..4).map(number).sum::<f32>() / area,
                    one_photon: number(33) / area,
                    hits: number(32),
                    rays,
                    sky: (8..12).map(number).sum(),
                    one_ray: number(46),
                    light: libm::ldexpf(steps as f32, power as i32 - 14 - 126),
                })
            })
            .collect()
    }

    /// Lights a few places in a world while the eye moves, and returns what cells knew in all pictures from `first` on.
    fn walk(
        world: &mut World,
        exposure: f32,
        eyes: &[(Vec3, Vec3)],
        first: u32,
        photons: u32,
    ) -> Vec<Known> {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let stage = Stage::new(&gpu, world, Way::Tree).expect("it fits");
        let effort = Effort {
            photons,
            coarse: 0.04,
            fine: 0.25,
            remember: 64,
            cells: 1 << 14,
            learned: 0.8,
        };
        let mut live = Live::new(&gpu, &stage, [64; 2], effort).expect("it fits");
        let mut all = Vec::new();
        for (at, ahead) in eyes {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let eye = Eye::towards(*at, *at + *ahead);
            live.encode(&gpu, &mut encoder, &stage, eye, [0.5; 2], exposure)
                .expect("the stage is the same");
            gpu.queue.submit(Some(encoder.finish()));
            if live.frames() > first {
                all.extend(known(&gpu, &live));
            }
        }
        all
    }

    /// Under an even sky, each ray from a floor finds as much as any other one. While the eye walks, new cells begin with a
    /// small part of their surface. A ray from there counted for the whole cell, like up to 25 others.
    #[test]
    fn no_ray_counts_like_many_others() {
        let mut world = World::new();
        let floor = Affine3A::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        let wall = Affine3A::from_translation(Vec3::new(0.0, 0.0, -6.0));
        for (size, place) in [(40.0, floor), (20.0, wall)] {
            let half = Matter::matte(Bands([0.5; 4]));
            world
                .add(Mesh::wall(Vec2::splat(size), 1.0), half, place)
                .expect("it is fine");
        }
        world.set_sky(Sky::even(Bands([100.0; 4])));
        let eyes: Vec<_> = (0..60_u8)
            .map(|step| {
                let at = Vec3::new(0.0, 1.5, -0.04 * f32::from(step));
                (at, Vec3::new(0.0, -0.8, -1.0))
            })
            .collect();
        let known = walk(&mut world, 0.01, &eyes, 0, 1 << 10);
        let usual = 4.0 * 100.0 * std::f32::consts::PI;
        let most = known.iter().map(|k| k.one_ray).fold(0.0, f32::max) / usual;
        assert!((0.9..8.0).contains(&most), "{most}");
    }

    /// A hall with a small window.
    fn build_a_hall(world: &mut World) {
        // A floor, a ceiling, both ends, a wall, and another one around a window.
        for (size, at) in [
            ([4.0, 0.2, 16.0], [0.0, -0.1, -6.0]),
            ([4.0, 0.2, 16.0], [0.0, 3.1, -6.0]),
            ([4.0, 3.0, 0.2], [0.0, 1.5, 2.1]),
            ([4.0, 3.0, 0.2], [0.0, 1.5, -14.1]),
            ([0.2, 3.0, 16.0], [-2.1, 1.5, -6.0]),
            ([0.2, 2.2, 16.0], [2.1, 1.1, -6.0]),
            ([0.2, 0.6, 16.0], [2.1, 2.7, -6.0]),
            ([0.2, 0.2, 7.9], [2.1, 2.3, -1.95]),
            ([0.2, 0.2, 7.9], [2.1, 2.3, -10.05]),
        ] {
            let half = Matter::matte(Bands([0.6; 4]));
            let place = Affine3A::from_translation(Vec3::from(at));
            world
                .add(Mesh::block(Vec3::from(size), 1.0), half, place)
                .expect("it is fine");
        }
    }

    /// Walks along the hall, and returns what cells knew. Before that, the eye rests until it isn't new there.
    fn walk_in_a_hall(world: &mut World, white: f32) -> Vec<Known> {
        build_a_hall(world);
        let eyes: Vec<_> = (0..168_u8)
            .map(|step| {
                let at = Vec3::new(-0.5, 1.5, 1.0 - 0.1 * f32::from(step.saturating_sub(128)));
                (at, Vec3::new(-0.3, -1.0, -1.0))
            })
            .collect();
        walk(world, 1.0 / white, &eyes, 128, 1 << 10)
    }

    /// A few rays from the floor of a hall find its small window. If one of the first rays of a new cell did, the cell was as
    /// bright as a lamp.
    #[test]
    fn a_new_cell_does_not_believe_a_single_ray() {
        let mut world = World::new();
        world.set_sky(Sky::even(Bands([1000.0; 4])));
        let white = 5.0;
        // What a cell shows of one ray that brought most of its light, compared to white.
        let shown: Vec<f32> = walk_in_a_hall(&mut world, white)
            .iter()
            .filter(|k| k.rays < 16.0 && k.one_ray > 0.9 * k.sky && k.one_ray > white * k.rays)
            .map(|k| (k.light - (k.sky - k.one_ray) / k.rays) / white)
            .collect();
        // Most others share such a ray with those around.
        assert!(shown.len() > 20, "{}", shown.len());
        let most = shown.iter().copied().fold(0.0, f32::max);
        assert!(most < 3.0, "{most}");
    }

    /// The same for a photon from a lamp behind the window. And a small cell that takes over from a larger one doesn't think
    /// that a photon brought more than all of its light, or it would be dark.
    #[test]
    fn a_new_cell_does_not_believe_a_single_photon() {
        let mut world = World::new();
        let bulb = Mesh::ball(0.05, 12);
        let lamp = Matter::lamp(Bands::ALL, 1e5, bulb.area());
        let place = Affine3A::from_translation(Vec3::new(4.0, 2.6, -6.0));
        world.add(bulb, lamp, place).expect("it is fine");
        let white = 5.0;
        let known = walk_in_a_hall(&mut world, white);
        let shown: Vec<f32> = known
            .iter()
            .filter(|k| k.frames < 32.0 && k.one_photon > 0.9 * k.lamps && k.one_photon > white)
            .map(|k| (k.light - (k.lamps - k.one_photon)) / white)
            .collect();
        assert!(shown.len() > 50, "{}", shown.len());
        let most = shown.iter().copied().fold(0.0, f32::max);
        assert!(most < 1.0, "{most}");
        let over = known.iter().filter(|k| k.one_photon > 1.01 * k.lamps);
        assert_eq!(over.count(), 0);
    }

    /// Hardly any photon finds the way through the window, but each of those is heavy. The cells around share it, so none of
    /// them glows, and all of them together are as bright as with many light photons.
    #[test]
    fn cells_share_a_heavy_photon() {
        let mut world = World::new();
        let bulb = Mesh::ball(0.05, 12);
        let lamp = Matter::lamp(Bands::ALL, 1e5, bulb.area());
        let place = Affine3A::from_translation(Vec3::new(4.0, 2.6, -6.0));
        world.add(bulb, lamp, place).expect("it is fine");
        build_a_hall(&mut world);
        let eyes = [(Vec3::new(-0.5, 1.5, 1.0), Vec3::new(-0.3, -1.0, -1.0)); 200];
        let [few, many] = [1 << 9, 1 << 13].map(|photons| {
            let known = walk(&mut world, 0.02, &eyes, 184, photons);
            let mut lights: Vec<f32> = known.iter().map(|k| k.light).collect();
            lights.sort_by(f32::total_cmp);
            let mean = lights.iter().sum::<f32>() / lights.len() as f32;
            let of_100 = |part: usize| lights[lights.len() * part / 100];
            [mean, of_100(80), of_100(99)]
        });
        println!(
            "{few:.2?} lux on average, on 80 and on 99 of 100 cells at most, {many:.2?} with more photons"
        );
        let [mean, most, all] = [0, 1, 2].map(|i| few[i] / many[i]);
        // 0.91, 0.30 and 1.99 when each cell kept what it got.
        assert!((mean - 1.0).abs() < 0.05 && most > 0.8 && all < 1.7);
    }

    /// Between two white walls, a photon goes to and fro and lands on the same cell again. For that cell, it is still a single
    /// one, or a curtain with folds would believe it.
    #[test]
    fn a_photon_that_comes_back_is_still_one() {
        let mut world = World::new();
        let white = Matter::matte(Bands([0.95; 4]));
        for side in [-1.0, 1.0] {
            let place = Affine3A::from_translation(Vec3::new(0.08 * side, 1.0, -2.0));
            world
                .add(Mesh::block(Vec3::new(0.1, 2.0, 4.0), 1.0), white, place)
                .expect("it is fine");
        }
        let bulb = Mesh::ball(0.02, 12);
        let lamp = Matter::lamp(Bands::ALL, 1e3, bulb.area());
        let place = Affine3A::from_translation(Vec3::new(0.0, 1.0, -3.9));
        world.add(bulb, lamp, place).expect("it is fine");
        let eyes = [(Vec3::new(0.0, 1.0, -0.1), Vec3::NEG_Z); 8];
        // So few that hardly any two meet.
        let known = walk(&mut world, 0.01, &eyes, 0, 16);
        // The part of all light of a cell that it believes to be from one photon.
        let parts: Vec<f32> = known
            .iter()
            .filter(|k| k.hits > 1.0 && k.lamps > 0.0 && k.lamps.is_finite())
            .map(|k| k.one_photon / k.lamps)
            .collect();
        let mean = parts.iter().sum::<f32>() / parts.len() as f32;
        // It would be 0.42 if each time counted for itself.
        assert!(parts.len() > 50 && mean > 0.55, "{mean}");
    }

    #[test]
    fn cells_know_how_the_sky_changed() {
        let level = |sky: f32, sun: f32| Level {
            sky,
            sun,
            whole: sky + 0.25 * sun,
            ..Level::NONE
        };
        let now = Level {
            sunnier: libm::log(3.0),
            ..level(200.0, 400.0)
        };
        let same = since(&now, &now);
        assert_eq!([same.sky, same.sun, same.photons, same.stays], [1.0; 4]);
        // Twice as bright a sky and four times the Sun: half of what one knew still counts, or what is new gets late.
        let brighter = since(&level(100.0, 100.0), &now);
        assert_eq!([brighter.sky, brighter.sun], [2.0, 4.0]);
        assert!((brighter.photons - 3.0).abs() < 1e-5);
        assert!((brighter.stays - 125.0 / 300.0).abs() < 1e-6);
        // Less light is not a reason to forget. Another place of it is.
        assert_eq!(since(&level(900.0, 900.0), &now).stays, 1.0);
        let turned = Level {
            shifted: 0.5,
            ..now
        };
        assert!((since(&now, &turned).stays - 0.135_335).abs() < 1e-5);
        // One can't scale light that wasn't there.
        let dawn = since(&Level::NONE, &now);
        assert_eq!([dawn.sky, dawn.sun, dawn.stays], [1.0, 1.0, 0.0]);
    }
}
