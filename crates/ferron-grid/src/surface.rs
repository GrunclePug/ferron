//! One smooth surface around many particles, on a grid of nodes.
//!
//! A [`Surface`] turns the particles of a liquid, or the grains of sand, snow or jelly, into
//! distances: how far each node of a grid is from the surface, below 0 inside of the matter. A
//! renderer finds the surface where the sign changes, for example along a ray through one cell
//! after another.
//!
//! ```no_run
//! use ferron_core::glam::Vec3;
//! use ferron_grid::D3;
//! use ferron_grid::surface::{Particles, Room, Surface, SurfaceError, SurfaceSettings};
//!
//! # fn draw(
//! #     gpu: &ferron_gpu::GpuContext,
//! #     encoder: &mut wgpu::CommandEncoder,
//! #     [positions, velocities, labels]: [&wgpu::Buffer; 3],
//! # ) -> Result<(), SurfaceError> {
//! let spacing = 0.02;
//! // Half a spacing between nodes, and a few nodes beyond the walls of a tank of 1 m.
//! let settings = SurfaceSettings::<D3> {
//!     walls: [[Some(0.0), Some(1.0)]; 3],
//!     ..SurfaceSettings::new(Vec3::splat(-0.04), 0.5 * spacing, [109; 3], spacing)
//! };
//! let surface = Surface::<D3>::new(gpu, Room::new(settings.nodes, 60_000))?;
//! let particles = Particles {
//!     positions,
//!     velocities,
//!     labels,
//!     colours: None,
//!     count: 60_000,
//! };
//! surface.encode(gpu, encoder, &settings, &particles)?;
//! let distances: &wgpu::Buffer = surface.distances();
//! # Ok(())
//! # }
//! ```
//!
//! # How it works
//!
//! Every particle adds to the nodes around it, which says how full they are. A blur makes that
//! smooth, and because the edge of something blurred has a known form, how full a node is then
//! says how far away the surface is. A wide blur gives a calm surface but loses thin sheets, and
//! a narrow one keeps them but shows every particle. So both are made, and the wide one decides
//! wherever they agree up to the noise of the particles. A particle that neither of them shows
//! gets a small ball.
//!
//! Walls and solids count as unknown instead of empty, and the matter goes on into them where it
//! touches them. `docs/design.md` has the reasons and the measurements.

use std::marker::PhantomData;

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_core::glam::Vec4;
use ferron_gpu::{CountingSort, GpuContext, GpuError, prelude};
use thiserror::Error;

/// Most solids that matter can lie against.
pub const MAX_SOLIDS: usize = 256;

/// Kinds of particles that can have a colour, and that [`SurfaceSettings::kinds`] can choose.
pub const KINDS: usize = 32;

/// Nodes in a brick, which one workgroup handles.
const BRICK: u32 = 64;

/// Threads in a workgroup that handles particles.
const THREADS: u32 = 256;

/// Widths of the two smooth fields, in particle spacings. The narrow one just hides the
/// particles, and the wide one is calm.
const NARROW: f32 = 0.8;
const WIDE: f32 = 1.4;

/// Most that [`SurfaceSettings::calm`] can be. A blur beyond that would need more than [`LONGEST`]
/// nodes, and without them there are steps in the surface.
const CALMEST: f32 = 2.0;

/// Most nodes that a blur looks to each side.
const LONGEST: u32 = 12;

/// A blur ends this many widths away from its middle.
const ENDS: f32 = 2.7;

/// Smallest distance between nodes, in particle spacings. A wide blur needs more than
/// [`LONGEST`] nodes below that.
const FINEST: f32 = 0.33;

/// Radius of a disc and of a ball as large as what a particle stands for, in particle spacings.
const BALL: [f32; 2] = [0.564_189_6, 0.620_350_5];

/// Radius of a blur for colours and velocities, in particle spacings.
const PAINT: f32 = 2.0;

/// What the matter of a picture is, and where to look for its surface.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceSettings<D: Dim> {
    /// Where the first node is, at the lowest coordinates.
    pub lower: D::Vec,
    /// Distance between nodes, at least a third of the particle spacing. Between 0.5 and 0.7 of
    /// it is best: closer is slower and hardly better, and with 1 small drops lose volume.
    pub step: f32,
    /// How many nodes there are along each axis. Leave 3 or more beyond the walls, so that the
    /// surface is closed there.
    pub nodes: D::PerAxis<u32>,
    /// Distance between particles at rest.
    pub spacing: f32,
    /// Which bits of a label say what kind of particle it is: 0xff for liquids, 0xf for
    /// materials.
    pub kind_bits: u32,
    /// The kinds that belong to the surface, with the lowest bit for kind 0. Others from
    /// [`KINDS`] on never do.
    pub kinds: u32,
    /// Take the particles where they will be in this much time if they keep going, or where they
    /// were if it is negative. They stop at walls.
    pub ahead: f32,
    /// Coordinates of the walls on the lower and the upper side of each axis, if there are any.
    pub walls: D::PerAxis<[Option<f32>; 2]>,
    /// Solid things in the matter, at most [`MAX_SOLIDS`].
    pub solids: Vec<Solid>,
    /// How far the matter reaches into the walls and solids that it touches.
    pub overlap: f32,
    /// How much smoother the surface is than that of a liquid, which has 1. It can be up to 2.
    /// Grains of matter that doesn't keep its volume, such as sand, lie less evenly and need more.
    /// Small shapes lose more of their edges.
    pub calm: f32,
    /// Linear sRGB colour of each kind, at most [`KINDS`]. Asks for [`Surface::colours`].
    pub colours: Option<Vec<[f32; 3]>>,
    /// Asks for [`Surface::velocities`].
    pub velocities: bool,
    /// Colours and velocities at all nodes in the matter, not only at those around its surface.
    /// Light that goes through it needs them.
    pub inside: bool,
}

impl<D: Dim> SurfaceSettings<D> {
    /// All particles of a liquid, without walls, solids, colours and velocities.
    pub fn new(lower: D::Vec, step: f32, nodes: D::PerAxis<u32>, spacing: f32) -> Self {
        Self {
            lower,
            step,
            nodes,
            spacing,
            kind_bits: 0xff,
            kinds: u32::MAX,
            ahead: 0.0,
            walls: D::per_axis(|_| [None; 2]),
            solids: vec![],
            overlap: 0.5 * step,
            calm: 1.0,
            colours: None,
            velocities: false,
            inside: false,
        }
    }
}

/// Something solid: a box with round edges, which can also be a ball or a capsule.
///
/// `Solid` in `surface.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Solid {
    /// The middle. In 2D, z doesn't matter.
    pub position: [f32; 3],
    /// How round the edges are. This much of it is around the box.
    pub radius: f32,
    /// Unit quaternion: x, y, z, w. In 2D only turns around z make sense.
    pub rotation: [f32; 4],
    /// Half of each side of the box, without the radius.
    pub half: [f32; 3],
    #[doc(hidden)]
    pub _pad: f32,
}

const _: () = assert!(size_of::<Solid>() == 48);

impl Solid {
    /// A ball.
    pub fn ball(position: [f32; 3], radius: f32) -> Self {
        Self {
            position,
            radius,
            rotation: [0.0, 0.0, 0.0, 1.0],
            half: [0.0; 3],
            _pad: 0.0,
        }
    }
}

/// The particles, as the simulation has them.
#[derive(Clone, Copy, Debug)]
pub struct Particles<'a> {
    /// `D::AXES` packed `f32` for each particle.
    pub positions: &'a wgpu::Buffer,
    /// As packed as the positions.
    pub velocities: &'a wgpu::Buffer,
    /// One `u32` for each particle. [`SurfaceSettings::kind_bits`] says where its kind is, and
    /// its number starts at the 8th bit.
    pub labels: &'a wgpu::Buffer,
    /// One `u32` for each number: a colour of its own, packed like those in
    /// [`Surface::colours`], or 0 for the colour of its kind.
    pub colours: Option<&'a wgpu::Buffer>,
    /// How many particles there are.
    pub count: u32,
}

/// How much a [`Surface`] can hold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Room<D: Dim> {
    /// Most nodes along each axis.
    pub nodes: D::PerAxis<u32>,
    /// Most particles.
    pub particles: u32,
    /// Whether there is room for colours.
    pub colours: bool,
    /// Whether there is room for velocities.
    pub velocities: bool,
}

impl<D: Dim> Room<D> {
    /// Room for distances only.
    pub fn new(nodes: D::PerAxis<u32>, particles: u32) -> Self {
        Self {
            nodes,
            particles,
            colours: false,
            velocities: false,
        }
    }

    fn nodes(&self) -> u64 {
        count_nodes::<D>(self.nodes)
    }

    fn bricks(&self) -> [u32; 3] {
        bricks::<D>(self.nodes)
    }

    fn paints(&self) -> bool {
        self.colours || self.velocities
    }

    /// Most cells of particles. They are at least 2 nodes wide.
    fn cells(&self) -> u32 {
        let cells = (0..D::AXES).map(|axis| self.nodes[axis].div_ceil(2) + 2);
        cells.product()
    }

    /// Keys for particles that are left out.
    fn others(&self) -> u32 {
        self.particles.div_ceil(BRICK)
    }
}

/// Why there is no [`Surface`].
#[derive(Debug, Error)]
pub enum SurfaceError {
    /// The spacing isn't a positive number.
    #[error("the spacing of the particles is {0}, but has to be above 0")]
    Spacing(f32),
    /// The nodes are too close to each other, or their distance isn't a number.
    #[error("the nodes are {step} apart, but have to be at least {least} for these particles")]
    Step {
        /// The distance between them.
        step: f32,
        /// The smallest that works.
        least: f32,
    },
    /// The surface can't be this calm.
    #[error("a surface can be up to {CALMEST} times as smooth as that of a liquid, not {0} times")]
    Calm(f32),
    /// There are no nodes along an axis, or more than there is room for.
    #[error("{nodes} nodes along axis {axis}, but there is room for 1 to {room}")]
    Nodes {
        /// 0 for x, 1 for y, 2 for z.
        axis: usize,
        /// How many there are.
        nodes: u32,
        /// How many there can be.
        room: u32,
    },
    /// There is no room for any particle, or for more than can be sorted.
    #[error("room for {0} particles, but it has to be for 1 to {max}", max = CountingSort::MAX_LEN)]
    Room(u32),
    /// There are more particles than there is room for.
    #[error("{count} particles, but there is room for {room}")]
    Particles {
        /// How many there are.
        count: u32,
        /// How many there can be.
        room: u32,
    },
    /// There are too many solids.
    #[error("{0} solids, but there can be at most {MAX_SOLIDS}")]
    Solids(usize),
    /// There are too many colours.
    #[error("{0} colours, but there are only {KINDS} kinds")]
    Colours(usize),
    /// Colours or velocities are asked for, but [`Room`] didn't say so.
    #[error("there is no room for {0}")]
    Unprepared(&'static str),
    /// The device can't do it.
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// `Field` in `surface.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Field {
    lower: [f32; 4],
    low_walls: [f32; 4],
    high_walls: [f32; 4],
    nodes: [u32; 4],
    bricks: [u32; 4],
    step: f32,
    spacing: f32,
    ahead: f32,
    overlap: f32,
    fullness: f32,
    most: f32,
    cut: f32,
    ball: f32,
    narrow: f32,
    wide: f32,
    kind_bits: u32,
    kinds: u32,
    count: u32,
    solids: u32,
    reach: u32,
    pad: u32,
}

const _: () = assert!(size_of::<Field>() == 144);

/// `Kernel` in `surface_blur.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Kernel {
    weights: [[f32; 4]; 4],
    width: f32,
    pairs: u32,
    narrow: u32,
    pad: u32,
}

const _: () = assert!(size_of::<Kernel>() == 80);

/// `Paint` in `surface_cells.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Paint {
    cells: [u32; 4],
    colours: [u32; KINDS],
    wide: f32,
    reach: f32,
    sorted: u32,
    has_own: u32,
    colour: u32,
    velocity: u32,
    inside: u32,
    pad: u32,
}

const _: () = assert!(size_of::<Paint>() == 176);

/// Four numbers for each list of bricks: the size of the work, and the length.
const EMPTY_LIST: [u32; 4] = [THREADS, 0, 1, 0];
const LISTS: u32 = 4;
const JOIN_LIST: u32 = 0;
const DONE_LIST: u32 = 1;
const Y_LIST: u32 = 2;
const X_LIST: u32 = 3;

fn count_nodes<D: Dim>(nodes: D::PerAxis<u32>) -> u64 {
    (0..D::AXES).map(|axis| u64::from(nodes[axis])).product()
}

fn bricks<D: Dim>(nodes: D::PerAxis<u32>) -> [u32; 3] {
    let side = if D::AXES == 2 { 8 } else { 4 };
    std::array::from_fn(|axis| {
        if axis < D::AXES {
            nodes[axis].div_ceil(side)
        } else {
            1
        }
    })
}

/// The limits a device needs for a [`Surface`] with this much room.
pub fn required_limits<D: Dim>(room: &Room<D>) -> wgpu::Limits {
    let base = wgpu::Limits::downlevel_defaults();
    let particles = u64::from(room.particles);
    let mut largest = (4 * room.nodes()).max(16 * particles + 16);
    if room.paints() {
        largest = largest.max(32 * particles);
    }
    if room.velocities {
        largest = largest.max(8 * room.nodes());
    }
    wgpu::Limits {
        max_buffer_size: base.max_buffer_size.max(largest),
        max_storage_buffer_binding_size: base.max_storage_buffer_binding_size.max(largest),
        max_storage_buffers_per_shader_stage: 8,
        ..base
    }
}

/// Weights for a blur that makes a field `width` spacings wide.
fn kernel(width: f32, step: f32, spacing: f32) -> Kernel {
    let nodes = width * spacing / step;
    // The weights of the particles are already half a node distance wide.
    let left = (nodes * nodes - 0.25).max(0.0);
    let pairs = ((ENDS * left.sqrt()).ceil() as u32).min(LONGEST);
    let mut weights = [Vec4::ZERO; 4];
    if left > 0.0 {
        for (four, weights) in (0_u8..).zip(&mut weights) {
            let away = Vec4::new(0.0, 1.0, 2.0, 3.0) + 4.0 * f32::from(four);
            let inside = Vec4::from_array(away.to_array().map(|k| f32::from(k <= pairs as f32)));
            *weights = (-0.5 / left * away * away).exp() * inside;
        }
    }
    weights[0].x = 1.0;
    let mut total = -1.0;
    let mut spread = 0.0;
    for (four, weights) in (0_u8..).zip(&weights) {
        let away = Vec4::new(0.0, 1.0, 2.0, 3.0) + 4.0 * f32::from(four);
        total += 2.0 * weights.element_sum();
        spread += 2.0 * weights.dot(away * away);
    }
    Kernel {
        weights: weights.map(|four| (four / total).to_array()),
        // The ends are cut off, so it is a bit less wide than asked for.
        width: step * (0.25 + spread / total).sqrt(),
        pairs,
        narrow: 0,
        pad: 0,
    }
}

/// Everything that depends on the settings of a picture.
struct Picture {
    field: Field,
    narrow: Kernel,
    wide: Kernel,
    paint: Paint,
}

fn picture<D: Dim>(
    room: &Room<D>,
    settings: &SurfaceSettings<D>,
    particles: &Particles<'_>,
) -> Result<Picture, SurfaceError> {
    let SurfaceSettings { step, spacing, .. } = *settings;
    if !(spacing.is_finite() && spacing > 0.0) {
        return Err(SurfaceError::Spacing(spacing));
    }
    let least = FINEST * spacing;
    if !(step.is_finite() && step >= least) {
        return Err(SurfaceError::Step { step, least });
    }
    if !(settings.calm > 0.0 && settings.calm <= CALMEST) {
        return Err(SurfaceError::Calm(settings.calm));
    }
    for axis in 0..D::AXES {
        let (nodes, room) = (settings.nodes[axis], room.nodes[axis]);
        if !(1..=room).contains(&nodes) {
            return Err(SurfaceError::Nodes { axis, nodes, room });
        }
    }
    if particles.count > room.particles {
        return Err(SurfaceError::Particles {
            count: particles.count,
            room: room.particles,
        });
    }
    if settings.solids.len() > MAX_SOLIDS {
        return Err(SurfaceError::Solids(settings.solids.len()));
    }
    let colours = settings.colours.as_deref().unwrap_or_default();
    if colours.len() > KINDS {
        return Err(SurfaceError::Colours(colours.len()));
    }
    if settings.colours.is_some() && !room.colours {
        return Err(SurfaceError::Unprepared("colours"));
    }
    if settings.velocities && !room.velocities {
        return Err(SurfaceError::Unprepared("velocities"));
    }

    let nodes = [0, 1, 2].map(|axis| {
        if axis < D::AXES {
            settings.nodes[axis]
        } else {
            1
        }
    });
    let bricks = bricks::<D>(settings.nodes);
    let with_product = |[x, y, z]: [u32; 3]| [x, y, z, x * y * z];
    let part = |from: &dyn Fn(usize) -> f32, other: f32| -> [f32; 4] {
        std::array::from_fn(|axis| if axis < D::AXES { from(axis) } else { other })
    };
    // Far enough away for every grid, and still exact enough to subtract.
    let far = 1e30;
    let finer = spacing / step;
    let fullness = if D::AXES == 2 {
        finer * finer
    } else {
        finer * finer * finer
    };
    let [mut narrow, wide] =
        [NARROW, WIDE].map(|width| kernel(width * settings.calm, step, spacing));
    narrow.narrow = 1;
    let ball = BALL[D::AXES - 2] * spacing;
    let field = Field {
        lower: part(&|axis| settings.lower[axis], 0.0),
        low_walls: part(&|axis| settings.walls[axis][0].unwrap_or(-far), -far),
        high_walls: part(&|axis| settings.walls[axis][1].unwrap_or(far), far),
        nodes: with_product(nodes),
        bricks: with_product(bricks),
        step,
        spacing,
        ahead: settings.ahead,
        overlap: settings.overlap,
        fullness,
        // Room for two particles at the same place.
        most: (0.85 * fullness).max(4.0),
        cut: 3.0 * step,
        // The straight lines between nodes cut off a part of every ball.
        ball: ball + (D::AXES - 1) as f32 / 12.0 * step * step / ball,
        narrow: narrow.width,
        wide: wide.width,
        kind_bits: settings.kind_bits,
        kinds: settings.kinds,
        count: particles.count,
        solids: settings.solids.len() as u32,
        reach: wide.pairs.div_ceil(if D::AXES == 2 { 8 } else { 4 }),
        pad: 0,
    };

    // The corner of a cell that the surface goes through is up to sqrt(3) node distances away
    // from it, and the matter can be a spacing away from there.
    let reach = (PAINT * finer).max(finer + settings.overlap / step + 1.75);
    let mut wide_cells = (reach.ceil() as u32).max(2);
    let cells = loop {
        let cells = [0, 1, 2].map(|axis| {
            if axis < D::AXES {
                nodes[axis].div_ceil(wide_cells) + 2
            } else {
                1
            }
        });
        if cells.iter().product::<u32>() <= room.cells() {
            break cells;
        }
        wide_cells += 1;
    };
    let mut packed = [0; KINDS];
    for (packed, colour) in packed.iter_mut().zip(colours) {
        *packed = pack_colour(*colour);
    }
    let paint = Paint {
        cells: [cells[0], cells[1], cells[2], room.cells()],
        colours: packed,
        wide: wide_cells as f32,
        reach,
        sorted: room.particles,
        has_own: u32::from(particles.colours.is_some()),
        colour: u32::from(settings.colours.is_some()),
        velocity: u32::from(settings.velocities),
        inside: u32::from(settings.inside),
        pad: 0,
    };
    Ok(Picture {
        field,
        narrow,
        wide,
        paint,
    })
}

/// A linear sRGB colour in one number: 8 bits each for the square roots of red, green and blue,
/// from the lowest bit on, and 255.
pub fn pack_colour(colour: [f32; 3]) -> u32 {
    let [r, g, b] = colour.map(|part| (part.clamp(0.0, 1.0).sqrt() * 255.0 + 0.5) as u8);
    u32::from_le_bytes([r, g, b, 255])
}

/// Turns particles into a smooth surface. See the [module](self).
pub struct Surface<D: Dim> {
    room: Room<D>,
    pipelines: Pipelines,
    buffers: Buffers,
    painter: Option<Painter>,
    dim: PhantomData<D>,
}

struct Pipelines {
    splat: wgpu::ComputePipeline,
    survey: wgpu::ComputePipeline,
    join: wgpu::ComputePipeline,
    choose: wgpu::ComputePipeline,
    add_edges: wgpu::ComputePipeline,
    add_before_z: wgpu::ComputePipeline,
    add_before_y: wgpu::ComputePipeline,
    /// One for each axis.
    blurs: Vec<wgpu::ComputePipeline>,
    soak: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    find_strays: wgpu::ComputePipeline,
    place_balls: wgpu::ComputePipeline,
    close: wgpu::ComputePipeline,
    assign: wgpu::ComputePipeline,
    collect: wgpu::ComputePipeline,
    brush: wgpu::ComputePipeline,
}

/// What depends on the room.
struct Buffers {
    field: wgpu::Buffer,
    narrow: wgpu::Buffer,
    wide: wgpu::Buffer,
    solids: wgpu::Buffer,
    flags: wgpu::Buffer,
    lists: wgpu::Buffer,
    bricks: wgpu::Buffer,
    near: wgpu::Buffer,
    strays: wgpu::Buffer,
    /// How full the nodes are, and later the balls of strays.
    sums: wgpu::Buffer,
    first: wgpu::Buffer,
    second: wgpu::Buffer,
    distances: wgpu::Buffer,
}

/// For colours and velocities.
struct Painter {
    paint: wgpu::Buffer,
    sort: CountingSort,
    dabs: wgpu::Buffer,
    colours: wgpu::Buffer,
    velocities: wgpu::Buffer,
    none: wgpu::Buffer,
}

impl Pipelines {
    fn new<D: Dim>(gpu: &GpuContext) -> Self {
        let common = [&prelude::<D>(), include_str!("shaders/surface.wgsl")].concat();
        let particles = include_str!("shaders/surface_particles.wgsl");
        let solids = include_str!("shaders/surface_solids.wgsl");
        let cells = include_str!("shaders/surface_cells.wgsl");
        let bricks = [&common, include_str!("shaders/surface_bricks.wgsl")].concat();
        let join = [&common, solids, include_str!("shaders/surface_join.wgsl")].concat();
        let gather = [
            &common,
            particles,
            cells,
            include_str!("shaders/surface_gather.wgsl"),
        ];
        let gather = gather.concat();
        let mut shaders = vec![
            (
                [
                    &common,
                    particles,
                    include_str!("shaders/surface_splat.wgsl"),
                ]
                .concat(),
                "splat",
            ),
            (bricks.clone(), "survey"),
            (join.clone(), "join"),
            (bricks.clone(), "choose"),
            (bricks.clone(), "add_edges"),
            (bricks.clone(), "add_before_z"),
            (bricks, "add_before_y"),
            (join, "soak"),
            (
                [&common, include_str!("shaders/surface_finish.wgsl")].concat(),
                "finish",
            ),
            (
                [
                    &common,
                    particles,
                    include_str!("shaders/surface_balls.wgsl"),
                ]
                .concat(),
                "find_strays",
            ),
            (
                [&common, include_str!("shaders/surface_strays.wgsl")].concat(),
                "place_balls",
            ),
            (
                [&common, solids, include_str!("shaders/surface_close.wgsl")].concat(),
                "close",
            ),
            (gather.clone(), "assign"),
            (gather, "collect"),
            (
                [&common, cells, include_str!("shaders/surface_paint.wgsl")].concat(),
                "brush",
            ),
        ];
        let lists = if D::AXES == 2 {
            &["X_LIST", "DONE_LIST"][..]
        } else {
            &["X_LIST", "Y_LIST", "DONE_LIST"]
        };
        for (axis, list) in lists.iter().enumerate() {
            let names = format!("const AXIS: u32 = {axis}u;\nconst LIST: u32 = {list};\n");
            let blur = include_str!("shaders/surface_blur.wgsl");
            shaders.push(([&common, &names, blur].concat(), "blur"));
        }
        let mut made = gpu.compute_pipelines(&shaders).into_iter();
        let mut next = || made.next().expect("one pipeline for each shader");
        Self {
            splat: next(),
            survey: next(),
            join: next(),
            choose: next(),
            add_edges: next(),
            add_before_z: next(),
            add_before_y: next(),
            soak: next(),
            finish: next(),
            find_strays: next(),
            place_balls: next(),
            close: next(),
            assign: next(),
            collect: next(),
            brush: next(),
            blurs: made.collect(),
        }
    }
}

fn uniform<T>(gpu: &GpuContext, label: &str) -> wgpu::Buffer {
    gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size_of::<T>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// A buffer that also says how much work there is.
fn work(gpu: &GpuContext, label: &str, len: u32) -> wgpu::Buffer {
    gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: u64::from(len) * 4,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl Buffers {
    fn new<D: Dim>(gpu: &GpuContext, room: &Room<D>) -> Self {
        let nodes = room.nodes() as u32;
        let bricks: u32 = room.bricks().iter().product();
        let solid = size_of::<Solid>() as u32 / 4;
        Self {
            field: uniform::<Field>(gpu, "surface-field"),
            narrow: uniform::<Kernel>(gpu, "surface-narrow"),
            wide: uniform::<Kernel>(gpu, "surface-wide"),
            solids: gpu.storage_buffer("surface-solids", MAX_SOLIDS as u32 * solid),
            flags: gpu.storage_buffer("surface-flags", bricks),
            lists: work(gpu, "surface-lists", LISTS * 4),
            bricks: gpu.storage_buffer("surface-bricks", LISTS * bricks),
            near: gpu.storage_buffer("surface-near", bricks * (MAX_SOLIDS as u32).div_ceil(32)),
            strays: work(gpu, "surface-strays", 4 + 4 * room.particles),
            sums: gpu.storage_buffer("surface-sums", nodes),
            first: gpu.storage_buffer("surface-first", nodes),
            second: gpu.storage_buffer("surface-second", nodes),
            distances: gpu.storage_buffer("surface-distances", nodes),
        }
    }
}

impl Painter {
    fn new<D: Dim>(gpu: &GpuContext, room: &Room<D>) -> Self {
        let nodes = room.nodes() as u32;
        let len = |wanted: bool, len: u32| if wanted { len } else { 2 };
        Self {
            paint: uniform::<Paint>(gpu, "surface-paint"),
            sort: CountingSort::new(gpu, room.particles, room.cells() + room.others()),
            dabs: gpu.storage_buffer("surface-dabs", 8 * room.particles),
            colours: gpu.storage_buffer("surface-colours", len(room.colours, nodes)),
            velocities: gpu.storage_buffer("surface-velocities", len(room.velocities, 2 * nodes)),
            none: gpu.storage_buffer("surface-none", 1),
        }
    }
}

fn check<D: Dim>(gpu: &GpuContext, room: &Room<D>) -> Result<(), SurfaceError> {
    if !(1..=CountingSort::MAX_LEN).contains(&room.particles) {
        return Err(SurfaceError::Room(room.particles));
    }
    for axis in 0..D::AXES {
        // Far more than fits, and few enough to multiply.
        let (nodes, most) = (room.nodes[axis], 1 << 16);
        if !(1..=most).contains(&nodes) {
            let room = most;
            return Err(SurfaceError::Nodes { axis, nodes, room });
        }
    }
    gpu.require_limits(&required_limits(room))?;
    Ok(())
}

/// Work on particles or bricks.
#[derive(Clone, Copy)]
enum Work<'a> {
    /// This many workgroups along each axis.
    Groups([u32; 3]),
    /// As many as it says at this place in a buffer.
    Listed(&'a wgpu::Buffer, u32),
}

impl<D: Dim> Surface<D> {
    /// Prepare for particles and nodes that fit in `room`.
    ///
    /// Fails if the room makes no sense or the device doesn't meet [`required_limits`].
    pub fn new(gpu: &GpuContext, room: Room<D>) -> Result<Self, SurfaceError> {
        check(gpu, &room)?;
        Ok(Self {
            pipelines: Pipelines::new::<D>(gpu),
            buffers: Buffers::new(gpu, &room),
            painter: room.paints().then(|| Painter::new(gpu, &room)),
            room,
            dim: PhantomData,
        })
    }

    /// Change the room, which is much faster than starting over. All buffers are new afterwards.
    ///
    /// Fails like [`Surface::new`], and changes nothing then.
    pub fn resize(&mut self, gpu: &GpuContext, room: Room<D>) -> Result<(), SurfaceError> {
        check(gpu, &room)?;
        self.buffers = Buffers::new(gpu, &room);
        self.painter = room.paints().then(|| Painter::new(gpu, &room));
        self.room = room;
        Ok(())
    }

    /// How much fits.
    pub fn room(&self) -> &Room<D> {
        &self.room
    }

    /// One `f32` for each node of the last settings, along x first, then y, then z: about how far
    /// it is from the surface in metres, and below 0 inside of the matter.
    ///
    /// More than 3 node distances away it is always 3 node distances. The surface is where it is
    /// 0 between two nodes.
    pub fn distances(&self) -> &wgpu::Buffer {
        &self.buffers.distances
    }

    /// One `u32` for each node, packed like [`pack_colour`] does, if there is room for them.
    ///
    /// Only the corners of cells that the surface goes through get a new one, and all nodes in the
    /// matter if [`SurfaceSettings::inside`] says so. [`SurfaceSettings::colours`] has to ask for it.
    pub fn colours(&self) -> Option<&wgpu::Buffer> {
        let painter = self.painter.as_ref().filter(|_| self.room.colours);
        painter.map(|painter| &painter.colours)
    }

    /// Two `u32` for each node, if there is room for them: x and y, and then z and 0, each two
    /// packed with `pack2x16float`, in metres per second.
    ///
    /// Only the corners of cells that the surface goes through get a new one, and only if
    /// [`SurfaceSettings::velocities`] asks for it.
    pub fn velocities(&self) -> Option<&wgpu::Buffer> {
        let painter = self.painter.as_ref().filter(|_| self.room.velocities);
        painter.map(|painter| &painter.velocities)
    }

    /// Record the work for one picture.
    ///
    /// Fails if the settings make no sense or need more than there is room for, and records
    /// nothing then.
    pub fn encode(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        settings: &SurfaceSettings<D>,
        particles: &Particles<'_>,
    ) -> Result<(), SurfaceError> {
        let picture = picture(&self.room, settings, particles)?;
        let (all, make) = (&self.buffers, &self.pipelines);
        gpu.record_write(encoder, &all.field, &[picture.field]);
        gpu.record_write(encoder, &all.narrow, &[picture.narrow]);
        gpu.record_write(encoder, &all.wide, &[picture.wide]);
        gpu.record_write(encoder, &all.solids, &settings.solids);
        gpu.record_write(encoder, &all.lists, &[EMPTY_LIST; LISTS as usize]);
        gpu.record_write(encoder, &all.strays, &EMPTY_LIST);
        encoder.clear_buffer(&all.sums, 0, Some(u64::from(picture.field.nodes[3]) * 4));
        encoder.clear_buffer(&all.flags, 0, None);

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("surface"),
            timestamp_writes: None,
        });
        let mut run = |pipeline: &wgpu::ComputePipeline, buffers: &[_], work: Work<'_>| {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &gpu.bind_group(pipeline, buffers), &[]);
            match work {
                Work::Groups([x, y, z]) => pass.dispatch_workgroups(x, y, z),
                Work::Listed(buffer, list) => {
                    pass.dispatch_workgroups_indirect(buffer, u64::from(list) * 16);
                }
            }
        };
        let each_particle = Work::Groups([particles.count.div_ceil(THREADS), 1, 1]);
        let [x, y, z, bricks] = picture.field.bricks;
        let each_brick = Work::Groups([bricks.div_ceil(BRICK), 1, 1]);
        let in_list = |list| Work::Listed(&all.lists, list);

        run(
            &make.splat,
            &[
                (0, &all.field),
                (1, particles.positions),
                (2, particles.velocities),
                (3, particles.labels),
                (4, &all.sums),
                (5, &all.flags),
            ],
            each_particle,
        );
        let listing = [
            (0, &all.field),
            (1, &all.flags),
            (2, &all.lists),
            (3, &all.bricks),
        ];
        let solid = [(4, &all.solids), (5, &all.near)];
        run(&make.survey, &[&listing[..], &solid].concat(), each_brick);
        let joining = [&listing[..], &solid, &[(6, &all.sums)]].concat();
        run(&make.join, &joining, in_list(JOIN_LIST));
        run(&make.choose, &listing[..2], each_brick);
        run(&make.add_edges, &listing, each_brick);
        if D::AXES == 3 {
            run(&make.add_before_z, &listing, each_brick);
        }
        run(&make.add_before_y, &listing, each_brick);

        // Each step needs another buffer to write to, so the one for distances helps out.
        let (narrow, wide, lists) = if D::AXES == 2 {
            (
                vec![&all.sums, &all.first, &all.second],
                vec![&all.sums, &all.distances, &all.first],
                &[X_LIST, DONE_LIST][..],
            )
        } else {
            (
                vec![&all.sums, &all.first, &all.distances, &all.second],
                vec![&all.sums, &all.first, &all.distances, &all.first],
                &[X_LIST, Y_LIST, DONE_LIST][..],
            )
        };
        for (kernel, way) in [(&all.narrow, narrow), (&all.wide, wide)] {
            for (axis, blur) in make.blurs.iter().enumerate() {
                let blurring = [
                    (0, &all.field),
                    (1, kernel),
                    (2, &all.lists),
                    (3, &all.bricks),
                    (4, way[axis]),
                    (5, way[axis + 1]),
                ];
                run(blur, &blurring, in_list(lists[axis]));
            }
            if kernel == &all.narrow {
                let soaking = [&listing[..], &[(6, &all.sums), (7, &all.second)]].concat();
                run(&make.soak, &soaking, in_list(DONE_LIST));
            }
        }

        run(
            &make.finish,
            &[
                (0, &all.field),
                (1, &all.flags),
                (2, &all.lists),
                (3, &all.bricks),
                (4, &all.second),
                (5, &all.first),
                (6, &all.distances),
                (7, &all.sums),
            ],
            in_list(DONE_LIST),
        );
        run(
            &make.find_strays,
            &[
                (0, &all.field),
                (1, particles.positions),
                (2, particles.velocities),
                (3, particles.labels),
                (4, &all.flags),
                (5, &all.distances),
                (6, &all.strays),
            ],
            each_particle,
        );
        run(
            &make.place_balls,
            &[(0, &all.field), (1, &all.strays), (2, &all.sums)],
            Work::Listed(&all.strays, 0),
        );
        run(
            &make.close,
            &[
                (0, &all.field),
                (1, &all.flags),
                (2, &all.solids),
                (3, &all.near),
                (4, &all.sums),
                (5, &all.distances),
            ],
            Work::Groups([x, y, z]),
        );
        drop(pass);

        if let Some(painter) = &self.painter
            && (settings.velocities || settings.colours.is_some())
        {
            gpu.record_write(encoder, &painter.paint, &[picture.paint]);
            painter.encode(gpu, encoder, make, all, particles, settings.inside);
        }
        Ok(())
    }
}

impl Painter {
    fn encode(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        make: &Pipelines,
        all: &Buffers,
        particles: &Particles<'_>,
        inside: bool,
    ) {
        let groups = (self.sort.order().size() / 4).div_ceil(u64::from(THREADS)) as u32;
        let run = |encoder: &mut wgpu::CommandEncoder,
                   pipeline: &wgpu::ComputePipeline,
                   buffers: &[_]| {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("surface-paint"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &gpu.bind_group(pipeline, buffers), &[]);
            if pipeline == &make.brush && inside {
                let bricks = (all.flags.size() / 4) as u32;
                pass.dispatch_workgroups(256, bricks.div_ceil(256), 1);
            } else if pipeline == &make.brush {
                pass.dispatch_workgroups_indirect(&all.lists, u64::from(DONE_LIST) * 16);
            } else {
                pass.dispatch_workgroups(groups, 1, 1);
            }
        };
        let gathering = [
            (0, &all.field),
            (1, particles.positions),
            (2, particles.velocities),
            (3, particles.labels),
            (4, &self.paint),
        ];
        let assigning = [&gathering[..], &[(5, self.sort.keys())]].concat();
        run(encoder, &make.assign, &assigning);
        self.sort.encode(encoder);
        let own = particles.colours.unwrap_or(&self.none);
        let collected = [(6, self.sort.order()), (7, own), (8, &self.dabs)];
        let collecting = [&gathering[..], &collected].concat();
        run(encoder, &make.collect, &collecting);
        run(
            encoder,
            &make.brush,
            &[
                (0, &all.field),
                (1, &self.paint),
                (2, &all.lists),
                (3, &all.bricks),
                (4, &all.distances),
                (5, self.sort.starts()),
                (6, &self.dabs),
                (7, &self.colours),
                (8, &self.velocities),
                (9, &all.flags),
            ],
        );
    }
}
