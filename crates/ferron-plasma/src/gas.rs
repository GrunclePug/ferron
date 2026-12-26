//! Magnetised gas on the graphics card.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, read_buffer};

use crate::PlasmaError;
use crate::begin::{Fill, Start};
use crate::physics::State;
use crate::plan::Plan;
use crate::settings::{Corners, Part, Settings, Slopes, Solver};
use crate::stage::{Draft, Stage, compute_pass, filled, uniform_buffer};
use crate::tools::Tools;

/// `Rules` in `grid.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct Rules {
    least: [f32; 2],
    trust: f32,
    fastest: f32,
    magnetic: f32,
    resistance: f32,
    courant: f32,
    until: f32,
    turning: [f32; 2],
    fixed: f32,
    drag: f32,
}

const _: () = assert!(size_of::<Rules>() == 48);

/// `Clock` in `clock.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct Clock {
    time: f32,
    lost: f32,
    step: f32,
    rate: f32,
    steps: u32,
    padding: [u32; 3],
}

const _: () = assert!(size_of::<Clock>() == 32);

/// Where a run is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Progress {
    /// The time since the start.
    pub time: f64,
    /// How long the last step was.
    pub step: f64,
    /// How many steps there were. Those that had no time left don't count.
    pub steps: u32,
}

impl From<Clock> for Progress {
    fn from(clock: Clock) -> Self {
        Self {
            time: f64::from(clock.time) - f64::from(clock.lost),
            step: clock.step.into(),
            steps: clock.steps,
        }
    }
}

/// From the numbers in [`Plasma::values`].
impl From<[f32; 8]> for State<f32> {
    fn from([density, pressure, x, y, z, a, b, c]: [f32; 8]) -> Self {
        Self {
            density,
            pressure,
            speed: [x, y, z],
            field: [a, b, c],
        }
    }
}

/// Binding numbers, the same in all shaders.
pub(crate) mod bind {
    pub const RULES: u32 = 0;
    pub const PRIMS: u32 = 1;
    pub const STOCK: u32 = 2;
    pub const FACES: u32 = 3;
    pub const FLOWS: u32 = 4;
    pub const EDGES: u32 = 5;
    pub const PLACES: u32 = 6;
    pub const CLOCK: u32 = 7;
    pub const FALL: u32 = 8;
    pub const DRIVE: u32 = 9;
    pub const INNER: u32 = 10;
    pub const FASTEST: u32 = 11;
    pub const SUMS: u32 = 12;
    pub const HISTORY: u32 = 13;
    pub const LOOK: u32 = 14;
    pub const PICTURE: u32 = 15;
    pub const POKE: u32 = 16;
}

pub(crate) struct Buffers {
    /// One for each binding number.
    pub all: Vec<wgpu::Buffer>,
}

impl Buffers {
    pub(crate) fn list(&self) -> Vec<&wgpu::Buffer> {
        self.all.iter().collect()
    }

    pub(crate) fn get(&self, binding: u32) -> &wgpu::Buffer {
        &self.all[binding as usize]
    }
}

/// Magnetised gas, followed on the graphics card.
pub struct Plasma {
    pub(crate) plan: Plan,
    rules: Rules,
    changed: bool,
    pub(crate) buffers: Buffers,
    pub(crate) library: Library,
    pub(crate) tools: Tools,
    /// What a step begins with, and its parts.
    tick: Vec<Stage>,
    parts: Vec<Stage>,
    pub(crate) settle: Vec<Stage>,
    /// If the cells around the grid and what follows from the gas still have to be worked out.
    fresh: bool,
    steps: u64,
}

/// What WGSL calls a number.
fn number(value: f64) -> String {
    format!("{:?}f", value as f32)
}

/// Constants about the grid and the kind of gas: see `grid.wgsl`.
pub(crate) fn constants(plan: &Plan, unit: f64) -> String {
    let settings = &plan.settings;
    let [a, b, c] = plan.cells;
    let pads = [0, 1, 2].map(|axis| plan.pad(axis));
    let [x, y, z] = plan.padded();
    let [dx, dy, dz] = plan.spacing().map(number);
    let mut borders = 0;
    for (axis, ends) in plan.borders.iter().enumerate() {
        for (upper, border) in ends.iter().enumerate() {
            borders |= border.number() << (4 * (2 * axis + upper));
        }
    }
    format!(
        "const CELLS = vec3i({a}, {b}, {c});\n\
         const PADS = vec3i({}, {}, {});\n\
         const PADDED = vec3i({x}, {y}, {z});\n\
         const COUNT = {}u;\n\
         const SPACING = vec3f({dx}, {dy}, {dz});\n\
         const BORDERS = {borders}u;\n\
         const UNIT = {};\n\
         const HEAT = {};\n\
         const FAST = {};\n\
         const CURVED = {};\n\
         const SPIN = {};\n\
         const FULL = {};\n\
         const UPWIND = {};\n\
         const RESISTS = {};\n\
         const TURNS = {};\n",
        pads[0],
        pads[1],
        pads[2],
        plan.len(),
        number(unit),
        number(settings.heat_ratio),
        settings.fast,
        plan.curved(),
        number(plan.spin()),
        settings.method.solver == Solver::Full,
        settings.method.corners == Corners::Upwind,
        settings.resistance > 0.0,
        settings.shear.is_some(),
    )
}

/// The parts of shaders that depend on the kind of gas and space.
pub(crate) struct Library {
    front: String,
    fast: bool,
    full: bool,
    curved: bool,
    falls: bool,
}

impl Library {
    fn new(plan: &Plan, unit: f64, falls: bool) -> Self {
        Self {
            front: constants(plan, unit),
            fast: plan.settings.fast,
            full: plan.settings.method.solver == Solver::Full,
            curved: plan.curved(),
            falls,
        }
    }

    /// A shader with these constants in front.
    pub(crate) fn source(&self, more: &str, modules: &[&str]) -> String {
        let mut text = self.front.clone();
        text.push_str(&format!("const FALLS = {};\n{more}\n", self.falls));
        text.push_str(include_str!("shaders/grid.wgsl"));
        for module in modules {
            text.push_str(module);
        }
        text
    }

    pub(crate) fn space(&self) -> String {
        let kind = if self.curved {
            include_str!("shaders/space_hole.wgsl")
        } else {
            include_str!("shaders/space_flat.wgsl")
        };
        [include_str!("shaders/space.wgsl"), kind].concat()
    }

    pub(crate) fn physics(&self) -> &'static str {
        if self.fast {
            include_str!("shaders/physics_fast.wgsl")
        } else {
            include_str!("shaders/physics_slow.wgsl")
        }
    }

    fn exchange(&self) -> String {
        let fan = match (self.full, self.fast) {
            (false, _) => include_str!("shaders/fan_none.wgsl"),
            (true, false) => include_str!("shaders/fan_slow.wgsl"),
            (true, true) => include_str!("shaders/fan_fast.wgsl"),
        };
        [include_str!("shaders/exchange.wgsl"), fan].concat()
    }

    /// Bindings, with that for places around a hole.
    pub(crate) fn bindings(&self, own: &[u32], space: bool) -> Vec<u32> {
        let mut all = own.to_vec();
        if self.curved && space {
            all.push(bind::PLACES);
        }
        all
    }
}

/// Work groups of 64 along x for this many places.
pub(crate) fn rows([x, y, z]: [usize; 3]) -> [u32; 3] {
    [x.div_ceil(64) as u32, y as u32, z as u32]
}

/// Places in the grid and `more` along axes with more than one cell.
pub(crate) fn wider(plan: &Plan, more: usize) -> [usize; 3] {
    std::array::from_fn(|axis| plan.cells[axis] + if plan.cells[axis] > 1 { more } else { 0 })
}

pub(crate) const PRIMS: &str = include_str!("shaders/prims.wgsl");
pub(crate) const PRIMS_OUT: &str = include_str!("shaders/prims_out.wgsl");
pub(crate) const CENTRE: &str = include_str!("shaders/centre.wgsl");
pub(crate) const CLOCK: &str = include_str!("shaders/clock.wgsl");
pub(crate) const STOCK: &str = include_str!("shaders/stock.wgsl");

/// Fill the cells around the grid.
pub(crate) fn borders(plan: &Plan, library: &Library, slot: usize) -> Vec<Draft> {
    let space = library.space();
    let active = (0..3).filter(|axis| plan.cells[*axis] > 1);
    active
        .map(|axis| {
            let more = format!("const AXIS = {axis}u;\nconst SLOT = {slot}u;");
            let size: [usize; 3] = std::array::from_fn(|k| match k {
                _ if k == axis => 2 * plan.pad(k),
                _ if k < axis => plan.padded()[k],
                _ => wider(plan, 1)[k],
            });
            Draft {
                source: library.source(
                    &more,
                    &[PRIMS_OUT, &space, include_str!("shaders/borders.wgsl")],
                ),
                entry: "border",
                bindings: library.bindings(
                    &[
                        bind::RULES,
                        bind::PRIMS,
                        bind::FACES,
                        bind::FALL,
                        bind::DRIVE,
                    ],
                    true,
                ),
                groups: [
                    size[0].div_ceil(8) as u32,
                    size[1].div_ceil(8) as u32,
                    size[2] as u32,
                ],
            }
        })
        .collect()
}

/// One part of a step.
fn part(plan: &Plan, library: &Library, part: &Part, slot: usize, to: usize) -> Vec<Draft> {
    let slopes = match part.slopes {
        Slopes::Flat => 0,
        Slopes::Linear => 1,
        Slopes::Curved => 2,
    };
    let more = format!(
        "const SLOPES = {slopes}u;\nconst SLOT = {slot}u;\nconst TO = {to}u;\n\
         const MIX = {};\nconst GO = {};\nconst CARRY = {};",
        number(part.mix),
        number(part.go),
        number(part.carry)
    );
    let space = library.space();
    let physics = library.physics();
    let exchange = library.exchange();
    let mut drafts = vec![];
    for axis in (0..3).filter(|axis| plan.cells[*axis] > 1) {
        let mut size = wider(plan, 2);
        size[axis] = plan.cells[axis] + 1;
        drafts.push(Draft {
            source: library.source(
                &format!("{more}\nconst AXIS = {axis}u;"),
                &[
                    PRIMS,
                    &space,
                    physics,
                    &exchange,
                    CENTRE,
                    include_str!("shaders/flow.wgsl"),
                ],
            ),
            entry: "flow",
            bindings: library.bindings(
                &[
                    bind::RULES,
                    bind::PRIMS,
                    bind::FACES,
                    bind::FLOWS,
                    bind::FALL,
                ],
                true,
            ),
            groups: rows(size),
        });
    }
    drafts.push(Draft {
        source: library.source(&more, &[PRIMS, &space, include_str!("shaders/inner.wgsl")]),
        entry: "electric",
        bindings: library.bindings(&[bind::PRIMS, bind::INNER], true),
        groups: rows(wider(plan, 2)),
    });
    drafts.push(Draft {
        source: library.source(
            &more,
            &[
                "fn face_area(k: u32) -> f32 { let d = turned(k, SPACING); return d.y * d.z; }\n",
                CLOCK,
                include_str!("shaders/corner.wgsl"),
            ],
        ),
        entry: "corners",
        bindings: vec![
            bind::RULES,
            bind::FACES,
            bind::FLOWS,
            bind::EDGES,
            bind::CLOCK,
            bind::DRIVE,
            bind::INNER,
        ],
        groups: rows(wider(plan, 1)),
    });
    if plan.curved() {
        drafts.push(Draft {
            source: library.source(&more, &[&space, include_str!("shaders/merge.wgsl")]),
            entry: "merge",
            bindings: library.bindings(&[bind::FLOWS, bind::EDGES], true),
            groups: rows(wider(plan, 1)),
        });
    }
    drafts.push(Draft {
        source: library.source(&more, &[PRIMS, CLOCK, include_str!("shaders/faces.wgsl")]),
        entry: "turn_faces",
        bindings: vec![
            bind::RULES,
            bind::PRIMS,
            bind::FACES,
            bind::EDGES,
            bind::CLOCK,
        ],
        groups: rows(wider(plan, 1)),
    });
    drafts.push(Draft {
        source: library.source(
            &more,
            &[
                PRIMS_OUT,
                &space,
                physics,
                CLOCK,
                CENTRE,
                STOCK,
                include_str!("shaders/change.wgsl"),
            ],
        ),
        entry: "change",
        bindings: library.bindings(
            &[
                bind::RULES,
                bind::PRIMS,
                bind::STOCK,
                bind::FACES,
                bind::FLOWS,
                bind::CLOCK,
                bind::FALL,
            ],
            true,
        ),
        groups: rows(plan.cells),
    });
    drafts.extend(borders(plan, library, to));
    drafts
}

impl Plasma {
    /// The limits a device needs for these settings.
    #[must_use]
    pub fn required_limits(settings: &Settings) -> wgpu::Limits {
        let padded = settings
            .cells()
            .map(|cells| u64::from(cells) + if cells > 1 { 6 } else { 0 });
        // What flows is the largest buffer: 8 numbers for each axis.
        let most = padded.iter().product::<u64>() * 96;
        let base = wgpu::Limits::default();
        wgpu::Limits {
            max_buffer_size: base.max_buffer_size.max(most),
            max_storage_buffer_binding_size: base.max_storage_buffer_binding_size.max(most),
            max_compute_workgroups_per_dimension: base
                .max_compute_workgroups_per_dimension
                .max(padded.into_iter().max().unwrap_or(1) as u32),
            ..base
        }
    }

    /// Set up gas. This submits what works out the cells around the grid, and doesn't wait for it.
    ///
    /// Fails if the settings or the gas make no sense, or the device doesn't meet
    /// [`Plasma::required_limits`].
    pub fn new(
        gpu: &GpuContext,
        settings: Settings,
        start: &Start<'_>,
    ) -> Result<Self, PlasmaError> {
        let plan = settings.plan()?;
        gpu.require_limits(&Self::required_limits(&settings))?;
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let fill = plan.fill(start, threads)?;
        let unit = unit(&plan, &fill);
        let fall = plan.fall(start);
        let library = Library::new(&plan, unit, fall.is_some());
        let buffers = buffers(gpu, &plan, &fill, unit, fall, plan.drive(start));

        let shear = settings.shear.unwrap_or_default();
        let rules = Rules {
            least: settings.least.map(|least| least as f32),
            trust: settings.trust as f32,
            fastest: settings.fastest as f32,
            magnetic: settings.magnetic as f32,
            resistance: settings.resistance as f32,
            courant: settings.courant as f32,
            until: f32::MAX,
            turning: [shear.spin as f32, shear.shear as f32],
            fixed: plan.rate().unwrap_or(0.0) as f32,
            drag: 1.0,
        };

        let mut tick = vec![];
        if rules.fixed == 0.0 {
            tick.push(Draft {
                source: library.source(
                    "",
                    &[
                        PRIMS,
                        library.physics(),
                        CLOCK,
                        include_str!("shaders/pace.wgsl"),
                    ],
                ),
                entry: "measure",
                bindings: vec![bind::RULES, bind::PRIMS, bind::FASTEST],
                groups: rows(plan.cells),
            });
        }
        tick.push(Draft {
            source: library.source(
                "",
                &[
                    PRIMS,
                    library.physics(),
                    CLOCK,
                    include_str!("shaders/pace.wgsl"),
                ],
            ),
            entry: "tick",
            bindings: vec![bind::RULES, bind::CLOCK, bind::FASTEST],
            groups: [1; 3],
        });
        let parts = settings.method.parts();
        let mut steps = vec![];
        for (n, one) in parts.iter().enumerate() {
            let to = usize::from(n + 1 < parts.len());
            steps.extend(part(&plan, &library, one, usize::from(n > 0), to));
        }
        let mut settle = vec![Draft {
            source: library.source(
                "",
                &[
                    PRIMS_OUT,
                    &library.space(),
                    library.physics(),
                    CENTRE,
                    STOCK,
                    include_str!("shaders/settle.wgsl"),
                ],
            ),
            entry: "settle",
            bindings: library.bindings(&[bind::PRIMS, bind::STOCK, bind::FACES], true),
            groups: rows(plan.cells),
        }];
        settle.extend(borders(&plan, &library, 0));
        let [ticks, parts, _] = [tick.len(), steps.len(), settle.len()];
        let drafts = tick.into_iter().chain(steps).chain(settle).collect();
        let mut stages = Stage::all(gpu, drafts, &buffers.list());
        let mut own = Self {
            tick: stages.by_ref().take(ticks).collect(),
            parts: stages.by_ref().take(parts).collect(),
            settle: stages.collect(),
            plan,
            rules,
            changed: true,
            buffers,
            library,
            tools: Tools::default(),
            fresh: true,
            steps: 0,
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        own.prepare(gpu, &mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
        Ok(own)
    }

    /// How many cells there are along each axis.
    #[must_use]
    pub fn cells(&self) -> [u32; 3] {
        self.plan.settings.cells()
    }

    /// The settings in use.
    #[must_use]
    pub fn settings(&self) -> &Settings {
        &self.plan.settings
    }

    /// Change how fast field slips through the gas. Only if it did so from the start.
    pub fn set_resistance(&mut self, resistance: f64) {
        if self.plan.settings.resistance > 0.0 {
            self.plan.settings.resistance = resistance.max(f64::from(f32::MIN_POSITIVE));
            self.rules.resistance = self.plan.settings.resistance as f32;
            self.changed = true;
        }
    }

    /// Let the ground move faster or slower than [`Start::drive`] says.
    pub fn set_drive(&mut self, share: f32) {
        self.rules.drag = share;
        self.changed = true;
    }

    /// Stop at this time. Steps after it do nothing.
    pub fn stop_at(&mut self, time: f64) {
        self.rules.until = time as f32;
        self.changed = true;
    }

    /// Record what has to be there before anything can be drawn or measured.
    pub(crate) fn prepare(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        if self.changed {
            gpu.record_write(encoder, self.buffers.get(bind::RULES), &[self.rules]);
            self.changed = false;
        }
        if self.fresh {
            let mut pass = compute_pass(encoder, "plasma start");
            for stage in &self.settle {
                stage.encode(&mut pass);
            }
            self.fresh = false;
        }
    }

    /// Record `steps` steps. Nothing is submitted.
    pub fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        self.prepare(gpu, encoder);
        let mut pass = compute_pass(encoder, "plasma");
        for _ in 0..steps {
            for stage in self.tick.iter().chain(&self.parts) {
                stage.encode(&mut pass);
            }
            self.steps += 1;
            self.tools.gauge(&mut pass, self.steps);
        }
    }

    /// How many steps were recorded.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The gas: 8 `f32` for each cell, with density, pressure, three parts of the speed and three of
    /// the field. The parts are those of [`State`]. There are [`Plasma::padding`] cells more at each
    /// end of the axes, and neighbours along the first axis are next to each other.
    #[must_use]
    pub fn values(&self) -> &wgpu::Buffer {
        self.buffers.get(bind::PRIMS)
    }

    /// How many cells there are around the grid at each end of an axis.
    #[must_use]
    pub fn padding(&self) -> [u32; 3] {
        [0, 1, 2].map(|axis| self.plan.pad(axis) as u32)
    }

    /// Wait for the time that the run has come to.
    pub fn read_progress(&self, gpu: &GpuContext) -> Result<Progress, PlasmaError> {
        let clock: Vec<Clock> = read_buffer(gpu, self.buffers.get(bind::CLOCK), 1)?;
        Ok(clock[0].into())
    }

    /// Wait for the gas in all cells of the grid, in the order of [`Plasma::places`].
    pub fn read_gas(&self, gpu: &GpuContext) -> Result<Vec<State<f32>>, PlasmaError> {
        let len = self.plan.len();
        let values: Vec<[f32; 8]> = read_buffer(gpu, self.values(), len)?;
        let gas = values.into_iter().enumerate();
        let own = gas.filter(|(index, _)| self.plan.inside(self.plan.place(*index)));
        Ok(own.map(|(_, q)| q.into()).collect())
    }

    /// The coordinates of the middles of all cells of the grid.
    pub fn places(&self) -> impl Iterator<Item = [f64; 3]> + use<> {
        let plan = self.plan;
        (0..plan.len())
            .map(move |index| plan.place(index))
            .filter(move |at| plan.inside(*at))
            .map(move |at| plan.middle(at))
    }

    /// Wait for the largest sum of what goes through the faces of a cell, as a whole number of the
    /// units that the field is kept in. It is 0 as long as nothing is wrong.
    pub fn read_divergence(&self, gpu: &GpuContext) -> Result<i64, PlasmaError> {
        let plan = &self.plan;
        let faces: Vec<[i32; 3]> = read_buffer(gpu, self.buffers.get(bind::FACES), plan.len())?;
        let mut most = 0;
        for index in 0..plan.len() {
            let at = plan.place(index);
            if !plan.inside(at) {
                continue;
            }
            let mut sum = 0_i64;
            for axis in (0..3).filter(|axis| plan.cells[*axis] > 1) {
                let mut next = at;
                next[axis] += 1;
                sum += i64::from(faces[plan.index(next)][axis]) - i64::from(faces[index][axis]);
            }
            most = most.max(sum.abs());
        }
        Ok(most)
    }
}

/// How much field through a face a whole number of 1 stands for.
fn unit(plan: &Plan, fill: &Fill) -> f64 {
    let d = plan.spacing();
    let faces = plan.faces(fill, |flux| flux);
    let mut most = 0.0;
    // As strong as the pressure could make it.
    let mut pushed = 0.0;
    for (index, face) in faces.iter().enumerate() {
        let at = plan.place(index);
        if !plan.inside(at) {
            continue;
        }
        let strong = libm::sqrt(2.0 * fill.prims[index].pressure);
        for k in 0..3 {
            most = f64::max(most, libm::fabs(face[k]));
            let across = d[(k + 1) % 3] * d[(k + 2) % 3];
            pushed = f64::max(pushed, strong * across * plan.stretch(at, k));
        }
    }
    let room = plan.settings.room;
    f64::max(room * most, 0.03 * room * pushed) / f64::from(1 << 30)
}

fn buffers(
    gpu: &GpuContext,
    plan: &Plan,
    fill: &Fill,
    unit: f64,
    fall: Option<Vec<f64>>,
    drive: Option<Vec<[f64; 3]>>,
) -> Buffers {
    let count = plan.len();
    let prims: Vec<[f32; 8]> = fill
        .prims
        .iter()
        .map(|q| {
            let ([x, y, z], [a, b, c]) = (q.speed, q.field);
            [q.density, q.pressure, x, y, z, a, b, c].map(|part| part as f32)
        })
        .collect();
    let mut faces = plan.faces(fill, |flux| libm::round(flux / unit) as i32);
    faces.extend_from_within(..);
    let mut places: Vec<[f32; 4]> = vec![];
    for radius in plan.radii() {
        places.push([radius.middle as f32, radius.face as f32, 0.0, 0.0]);
    }
    for row in plan.rows() {
        for [sin, cos, grow] in [row.middle, row.face] {
            places.push([sin as f32, cos as f32, grow as f32, row.merged as f32]);
        }
    }
    let fall: Vec<f32> = fall
        .unwrap_or_default()
        .iter()
        .map(|fall| *fall as f32)
        .collect();
    let drive: Vec<[f32; 4]> = drive
        .unwrap_or_default()
        .iter()
        .map(|[x, y, z]| [*x as f32, *y as f32, *z as f32, 0.0])
        .collect();
    let empty = |label, len: usize| gpu.storage_buffer(label, len as u32);
    Buffers {
        all: vec![
            uniform_buffer(gpu, "plasma rules", &[0; size_of::<Rules>()]),
            filled(gpu, "plasma", bytemuck::cast_slice(&prims)),
            empty("plasma stock", count * 12),
            filled(gpu, "plasma faces", bytemuck::cast_slice(&faces)),
            empty("plasma flows", count * 24),
            empty("plasma edges", count * 4),
            filled(gpu, "plasma places", bytemuck::cast_slice(&places)),
            empty("plasma clock", 8),
            filled(gpu, "plasma fall", bytemuck::cast_slice(&fall)),
            filled(gpu, "plasma drive", bytemuck::cast_slice(&drive)),
            empty("plasma electric field", count * 4),
            empty("plasma pace", 1),
            empty(
                "plasma sums",
                12 * (plan.cells[2] * (plan.cells[1] + 1) + 1),
            ),
            // What few programs need gets its size when they do.
            empty("plasma history", 4),
            uniform_buffer(gpu, "plasma look", &[0; 16]),
            empty("plasma picture", 4),
            uniform_buffer(gpu, "plasma poke", &[0; 48]),
        ],
    }
}
