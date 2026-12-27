//! Measuring, drawing and changing gas while it moves.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, Later, read_buffer};

use crate::gas::{CLOCK, Clock, Library, PRIMS, PRIMS_OUT, Plasma, STOCK, bind, rows, wider};
use crate::plan::Plan;
use crate::stage::{Draft, Stage, compute_pass};
use crate::{PlasmaError, Progress, State};

/// Steps that are remembered of what fell into a hole.
const HISTORY: u32 = 4096;

/// What there is in the whole grid.
///
/// Along axes with one cell it is for a length of 1. Around a hole it is as seen from far away, for
/// the whole circle.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Totals {
    /// Mass.
    pub mass: f64,
    /// Momentum along x, y and z. Around a hole, the last one is the angular momentum around the
    /// axis, and the others mean little.
    pub momentum: [f64; 3],
    /// Energy without that of the mass.
    pub energy: f64,
    /// Entropy times mass, `p / ρ^Γ`. It grows in shocks.
    pub entropy: f64,
    /// How much of the energy is field, as seen by somebody at rest.
    pub field: f64,
    /// And how much is heat.
    pub heat: f64,
    /// The largest sum of what goes through the faces of a cell, in the units that the field is kept
    /// in. It is 0 as long as nothing is wrong.
    pub divergence: f64,
}

/// What fell through a ball around the hole in a step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fall {
    /// When the step ended, and how long it was.
    pub time: f64,
    /// See `time`.
    pub step: f64,
    /// Mass that fell in for each unit of time.
    pub mass: f64,
    /// Energy without that of the mass. Below 0 if the hole gives some to the jets.
    pub energy: f64,
    /// Angular momentum around the axis.
    pub momentum: f64,
    /// The field through one half of the ball: `½ ∫ |B^r|`. By the square root of `mass`, it is
    /// about 15 where the field is so strong that it holds the gas back (Tchekhovskoy et al. 2011,
    /// whose units make it 50).
    pub field: f64,
}

impl Fall {
    /// How much more energy comes out than falls in, by the mass that falls in. Above 1, the hole
    /// pays for it with its spin (Blandford and Znajek 1977).
    #[must_use]
    pub fn efficiency(&self) -> f64 {
        -self.energy / self.mass
    }

    /// The field by the square root of the mass.
    #[must_use]
    pub fn magnetism(&self) -> f64 {
        self.field / libm::sqrt(self.mass.max(1e-30))
    }
}

/// A number for each cell that can be drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantity {
    /// Mass in a volume, for somebody who moves with the gas.
    Density,
    /// The pressure of the gas.
    Pressure,
    /// Pressure by density.
    Temperature,
    /// How fast the gas is, or `γv` for fast gas.
    Speed,
    /// How strong the field is that the gas sees.
    Field,
    /// How many times larger the pressure of the gas is than that of the field.
    Beta,
    /// The field for each mass: `b²/ρ`.
    Magnetisation,
    /// The curl of the field: the current. In 2D it is the part that points out of the plane, with
    /// its sign. Only in flat space.
    Current,
    /// The same of the speed: how much the gas turns.
    Turning,
    /// The field along the last axis, with its sign.
    Across,
}

/// Which arrows go with the numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arrows {
    /// None: one `f32` for each cell.
    None,
    /// The field: four `f32` for each cell, the number and three parts.
    Field,
    /// The speed, in the same way.
    Speed,
}

/// What to write for each cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Look {
    /// The number.
    pub quantity: Quantity,
    /// What comes with it.
    pub arrows: Arrows,
}

/// Something that is done to the gas at a place. It fades out like `exp(-(distance/radius)²)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Poke {
    /// Where, in x, y and z. Around a hole they are counted from its middle, with z along its axis,
    /// and with one cell around the axis x is the distance from it.
    pub at: [f64; 3],
    /// How far it reaches.
    pub radius: f64,
    /// Speed that is added.
    pub push: [f64; 3],
    /// The pressure grows by a factor of `exp` of this.
    pub heat: f64,
    /// The density grows by a factor of `exp` of this.
    pub mass: f64,
    /// The way that a ring of field turns around, which is added, times its strength.
    pub ring: [f64; 3],
}

/// `Poke` in `poke.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct RawPoke {
    at: [f32; 3],
    radius: f32,
    push: [f32; 3],
    heat: f32,
    turn: [f32; 3],
    mass: f32,
}

const _: () = assert!(size_of::<RawPoke>() == 48);

/// What is only set up when it is needed.
#[derive(Default)]
pub(crate) struct Tools {
    totals: Vec<Stage>,
    /// What is on its way back: the totals, the clock, what fell in, and a row of gas.
    sums: Later<[f32; 4]>,
    clock: Later<Clock>,
    falls: Later<[f32; 8]>,
    row: Later<[f32; 8]>,
    /// The first ones write numbers, the second ones arrows too.
    looks: [Option<(Stage, wgpu::Buffer)>; 2],
    gauge: Vec<Stage>,
    every: u32,
    poke_gas: Vec<Stage>,
    poke_field: Vec<Stage>,
}

impl Tools {
    pub(crate) fn gauge(&self, pass: &mut wgpu::ComputePass<'_>, step: u64) {
        if !self.gauge.is_empty() && step.is_multiple_of(self.every.into()) {
            for stage in &self.gauge {
                stage.encode(pass);
            }
        }
    }
}

fn totals(plan: &Plan, library: &Library) -> Vec<Draft> {
    let [_, y, z] = plan.cells.map(|cells| cells as u32);
    let source = library.source(
        "",
        &[
            PRIMS,
            &library.space(),
            library.physics(),
            STOCK,
            include_str!("shaders/sums.wgsl"),
        ],
    );
    let first = library.bindings(&[bind::PRIMS, bind::STOCK, bind::FACES, bind::SUMS], true);
    vec![
        Draft {
            source: source.clone(),
            entry: "add_first",
            bindings: first,
            groups: [(y * z).div_ceil(16), 1, 1],
        },
        Draft {
            source: source.clone(),
            entry: "add_second",
            bindings: vec![bind::SUMS],
            groups: [z.div_ceil(16), 1, 1],
        },
        Draft {
            source,
            entry: "add_last",
            bindings: vec![bind::SUMS],
            groups: [1; 3],
        },
    ]
}

/// What fell in, in the order of time, from the numbers of `gauge.wgsl`.
fn falls_from(numbers: &[[f32; 8]]) -> Vec<Fall> {
    let mut falls: Vec<_> = numbers.iter().filter(|fall| fall[6] > 0.0).collect();
    falls.sort_by(|a, b| a[4].total_cmp(&b[4]));
    let falls = falls.into_iter().map(|fall| {
        let [mass, energy, momentum, field, time, step, ..] = fall.map(f64::from);
        Fall {
            time,
            step,
            mass,
            energy,
            momentum,
            field,
        }
    });
    falls.collect()
}

impl Plasma {
    /// Where the totals are in their buffer.
    fn total_place(&self) -> usize {
        let [_, y, z] = self.plan.cells;
        3 * (y * z + z)
    }

    fn total_from(&self, sums: &[[f32; 4]]) -> Totals {
        let by = self.plan.volume();
        let [mass, x, y, z] = sums[0].map(|sum| f64::from(sum) * by);
        let [energy, entropy, field, heat] = sums[1].map(|sum| f64::from(sum) * by);
        Totals {
            mass,
            momentum: [x, y, z],
            energy,
            entropy,
            field,
            heat,
            divergence: sums[2][0].into(),
        }
    }

    fn encode_sums(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.prepare(gpu, encoder);
        if self.tools.totals.is_empty() {
            let drafts = totals(&self.plan, &self.library);
            self.tools.totals = Stage::all(gpu, drafts, &self.buffers.list()).collect();
        }
        let mut pass = compute_pass(encoder, "plasma totals");
        for stage in &self.tools.totals {
            stage.encode(&mut pass);
        }
    }

    /// Add up what there is. [`Plasma::take_totals`] has the result some frames later.
    pub fn encode_totals(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.encode_sums(gpu, encoder);
        let place = self.total_place();
        let sums = self.buffers.get(bind::SUMS);
        self.tools.sums.encode(gpu, encoder, sums, place, 3);
    }

    /// The last totals that have arrived. With `patient`, it waits for those on their way.
    pub fn take_totals(
        &mut self,
        gpu: &GpuContext,
        patient: bool,
    ) -> Result<Option<Totals>, PlasmaError> {
        let sums = self.tools.sums.take(gpu, patient)?;
        Ok(sums.map(|sums| self.total_from(&sums)))
    }

    /// Add up what there is and wait for it.
    pub fn read_totals(&mut self, gpu: &GpuContext) -> Result<Totals, PlasmaError> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.encode_sums(gpu, &mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
        let place = self.total_place();
        let sums: Vec<[f32; 4]> = read_buffer(gpu, self.buffers.get(bind::SUMS), place + 3)?;
        Ok(self.total_from(&sums[place..]))
    }

    /// From now on, measure what falls through the ball of cells next to `radius` in every `every`th
    /// step. The last 4096 of them are kept.
    ///
    /// # Panics
    ///
    /// If this isn't around a hole, or `every` is 0.
    pub fn watch(&mut self, gpu: &GpuContext, radius: f64, every: u32) {
        assert!(
            self.plan.curved(),
            "only a hole has something that falls in"
        );
        assert!(every > 0, "every step or fewer");
        let first = self.plan.pad(0);
        let faces = &self.plan.radii()[first..=first + self.plan.cells[0]];
        let place = faces.partition_point(|column| column.face < radius);
        let place = place.min(self.plan.cells[0]);
        let more =
            format!("const GAUGE = {place};\nconst HISTORY = {HISTORY}u;\nconst EVERY = {every}u;");
        let source = self
            .library
            .source(&more, &[CLOCK, include_str!("shaders/gauge.wgsl")]);
        self.buffers.all[bind::HISTORY as usize] =
            gpu.storage_buffer("plasma history", HISTORY * 8);
        let drafts = vec![
            Draft {
                source: source.clone(),
                entry: "gauge_rows",
                bindings: vec![bind::FACES, bind::FLOWS, bind::SUMS],
                groups: [(self.plan.cells[1] as u32).div_ceil(16), 1, 1],
            },
            Draft {
                source,
                entry: "gauge_all",
                bindings: vec![bind::CLOCK, bind::SUMS, bind::HISTORY],
                groups: [1; 3],
            },
        ];
        self.tools.gauge = Stage::all(gpu, drafts, &self.buffers.list()).collect();
        self.tools.every = every;
    }

    /// Wait for what fell in since [`Plasma::watch`], in the order of time.
    pub fn read_falls(&self, gpu: &GpuContext) -> Result<Vec<Fall>, PlasmaError> {
        if self.tools.gauge.is_empty() {
            return Ok(vec![]);
        }
        let buffer = self.buffers.get(bind::HISTORY);
        let numbers: Vec<[f32; 8]> = read_buffer(gpu, buffer, HISTORY as usize)?;
        Ok(falls_from(&numbers))
    }

    /// Copy what fell in since [`Plasma::watch`]. [`Plasma::take_falls`] has it some frames later.
    pub fn encode_falls(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        if !self.tools.gauge.is_empty() {
            let buffer = self.buffers.get(bind::HISTORY);
            let falls = &mut self.tools.falls;
            falls.encode(gpu, encoder, buffer, 0, HISTORY as usize);
        }
    }

    /// The last ones that have arrived, in the order of time. With `patient`, it waits for those on
    /// their way.
    pub fn take_falls(
        &mut self,
        gpu: &GpuContext,
        patient: bool,
    ) -> Result<Option<Vec<Fall>>, PlasmaError> {
        let numbers = self.tools.falls.take(gpu, patient)?;
        Ok(numbers.map(|numbers| falls_from(&numbers)))
    }

    /// Copy the time that the run has come to. [`Plasma::take_progress`] has it some frames later.
    pub fn encode_progress(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.prepare(gpu, encoder);
        let clock = self.buffers.get(bind::CLOCK);
        self.tools.clock.encode(gpu, encoder, clock, 0, 1);
    }

    /// The last time that has arrived. With `patient`, it waits for the one on its way.
    pub fn take_progress(
        &mut self,
        gpu: &GpuContext,
        patient: bool,
    ) -> Result<Option<Progress>, PlasmaError> {
        let clock = self.tools.clock.take(gpu, patient)?;
        Ok(clock.map(|clock| Progress::from(clock[0])))
    }

    /// Copy the gas in a row of cells along the first axis, at these places along the others.
    /// [`Plasma::take_row`] has it some frames later.
    pub fn encode_row(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        [y, z]: [u32; 2],
    ) {
        self.prepare(gpu, encoder);
        let at = |axis: usize, place: u32| (place as usize).min(self.plan.cells[axis] - 1);
        let first = self.plan.index([0, at(1, y) as i32, at(2, z) as i32]);
        let gas = self.buffers.get(bind::PRIMS);
        let row = &mut self.tools.row;
        row.encode(gpu, encoder, gas, first, self.plan.cells[0]);
    }

    /// The last row that has arrived. With `patient`, it waits for the one on its way.
    pub fn take_row(
        &mut self,
        gpu: &GpuContext,
        patient: bool,
    ) -> Result<Option<Vec<State<f32>>>, PlasmaError> {
        let row = self.tools.row.take(gpu, patient)?;
        Ok(row.map(|row| row.into_iter().map(State::from).collect()))
    }

    /// Write numbers for all cells of the grid into a buffer, to draw them: neighbours along the
    /// first axis are next to each other. The buffer stays the same for the same kind of
    /// [`Arrows`].
    pub fn encode_look(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        look: Look,
    ) -> &wgpu::Buffer {
        self.prepare(gpu, encoder);
        let (kind, stride) = match look.arrows {
            Arrows::None => (0, 1),
            Arrows::Field | Arrows::Speed => (1, 4),
        };
        if self.tools.looks[kind].is_none() {
            let cells: usize = self.plan.cells.iter().product();
            let picture = gpu.storage_buffer("plasma picture", cells as u32 * stride);
            let draft = Draft {
                source: self.library.source(
                    &format!("const STRIDE = {stride}u;"),
                    &[
                        PRIMS,
                        &self.library.space(),
                        include_str!("shaders/look.wgsl"),
                    ],
                ),
                entry: "draw",
                bindings: self
                    .library
                    .bindings(&[bind::PRIMS, bind::LOOK, bind::PICTURE], true),
                groups: rows(self.plan.cells),
            };
            let mut buffers = self.buffers.list();
            buffers[bind::PICTURE as usize] = &picture;
            let stage = Stage::all(gpu, vec![draft], &buffers).next();
            self.tools.looks[kind] = stage.map(|stage| (stage, picture));
        }
        let numbers = [
            look.quantity as u32,
            u32::from(look.arrows == Arrows::Speed),
            0,
            0,
        ];
        gpu.record_write(encoder, self.buffers.get(bind::LOOK), &[numbers]);
        let (stage, picture) = self.tools.looks[kind]
            .as_ref()
            .expect("it was just made if it was missing");
        let mut pass = compute_pass(encoder, "plasma look");
        stage.encode(&mut pass);
        picture
    }

    /// Do something to the gas at a place.
    pub fn poke(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, poke: Poke) {
        self.prepare(gpu, encoder);
        if self.tools.poke_gas.is_empty() {
            self.make_pokes(gpu);
        }
        let short = |v: [f64; 3]| v.map(|part| part as f32);
        let raw = RawPoke {
            at: short(poke.at),
            radius: poke.radius as f32,
            push: short(poke.push),
            heat: poke.heat as f32,
            turn: short(poke.ring),
            mass: poke.mass as f32,
        };
        gpu.record_write(encoder, self.buffers.get(bind::POKE), &[raw]);
        let mut pass = compute_pass(encoder, "plasma poke");
        if poke.ring != [0.0; 3] {
            for stage in &self.tools.poke_field {
                stage.encode(&mut pass);
            }
        }
        for stage in self.tools.poke_gas.iter().chain(&self.settle) {
            stage.encode(&mut pass);
        }
    }

    fn make_pokes(&mut self, gpu: &GpuContext) {
        let library = &self.library;
        let space = library.space();
        let poke = include_str!("shaders/poke.wgsl");
        // The faces start and end in the same slot, and no time passes.
        let still = "const SLOT = 0u;\nconst TO = 0u;\nconst GO = 0.0f;\nconst CARRY = 0.0f;";
        let mut drafts = vec![
            Draft {
                source: library.source(still, &[PRIMS_OUT, &space, poke]),
                entry: "poke_gas",
                bindings: library.bindings(&[bind::PRIMS, bind::POKE], true),
                groups: rows(self.plan.cells),
            },
            Draft {
                source: library.source(still, &[PRIMS_OUT, &space, poke]),
                entry: "poke_edges",
                bindings: library.bindings(&[bind::EDGES, bind::POKE], true),
                groups: rows(wider(&self.plan, 1)),
            },
        ];
        if self.plan.curved() {
            drafts.push(Draft {
                source: library.source(still, &[&space, include_str!("shaders/merge.wgsl")]),
                entry: "merge",
                bindings: library.bindings(&[bind::FLOWS, bind::EDGES], true),
                groups: rows(wider(&self.plan, 1)),
            });
        }
        drafts.push(Draft {
            source: library.source(still, &[PRIMS, CLOCK, include_str!("shaders/faces.wgsl")]),
            entry: "turn_faces",
            bindings: vec![
                bind::RULES,
                bind::PRIMS,
                bind::FACES,
                bind::EDGES,
                bind::CLOCK,
            ],
            groups: rows(wider(&self.plan, 1)),
        });
        let mut stages = Stage::all(gpu, drafts, &self.buffers.list());
        self.tools.poke_gas = stages.by_ref().take(1).collect();
        self.tools.poke_field = stages.collect();
    }
}

/// Writes gas around a hole as `ferron-blackhole` reads it: a `Cell` for each cell of the grid.
/// Its `CellGrid` takes the numbers of [`Hole`](crate::Hole) as they are.
pub struct CellWriter {
    stage: Stage,
    snapshots: u32,
}

impl CellWriter {
    /// For a buffer with room for this many snapshots of 32 bytes for each cell.
    ///
    /// # Panics
    ///
    /// If the gas isn't around a hole.
    #[must_use]
    pub fn new(gpu: &GpuContext, plasma: &Plasma, target: &wgpu::Buffer) -> Self {
        assert!(plasma.plan.curved(), "the cells are those around a hole");
        let library = &plasma.library;
        let draft = Draft {
            source: library.source(
                "",
                &[PRIMS, &library.space(), include_str!("shaders/cells.wgsl")],
            ),
            entry: "write_cells",
            bindings: library.bindings(&[bind::PRIMS, bind::LOOK, bind::PICTURE], true),
            groups: rows(plasma.plan.cells),
        };
        let mut buffers = plasma.buffers.list();
        buffers[bind::PICTURE as usize] = target;
        let cells: usize = plasma.plan.cells.iter().product();
        let stage = Stage::all(gpu, vec![draft], &buffers)
            .next()
            .expect("there is one draft");
        Self {
            stage,
            snapshots: (target.size() / (cells as u64 * 32)) as u32,
        }
    }

    /// Write the gas as it is now into one of the snapshots.
    ///
    /// # Panics
    ///
    /// If the buffer has fewer of them.
    pub fn encode(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        plasma: &mut Plasma,
        snapshot: u32,
    ) {
        assert!(snapshot < self.snapshots, "the buffer has room for it");
        plasma.prepare(gpu, encoder);
        gpu.record_write(
            encoder,
            plasma.buffers.get(bind::LOOK),
            &[[0, 0, snapshot, 0]],
        );
        let mut pass = compute_pass(encoder, "plasma cells");
        self.stage.encode(&mut pass);
    }
}
