//! Clouds with a depth, on the graphics card.
//!
//! How dense a cloud is comes from the same noise as that of the flat layer, so seen from straight below both have the
//! same shape and the same depth. Smaller lumps in space are added to it. A grid of cells holds light that was scattered
//! often, and gets one more order of it in each frame. Light that was only bent by small angles, but for one time,
//! comes from a table. A picture of half the sky is made in parts, while two finished ones are shown: rays look the
//! clouds up there, so mirrors and glass show them, too. Far away, everything repeats.

use std::f64::consts::PI;

use bytemuck::{Pod, Zeroable};
use ferron_gpu::GpuContext;
use glam::{Vec2, Vec3};

use crate::air::{Drops, Fine, Layer, Spread};
use crate::layout::{Kind, layout, module};
use crate::stage::Stage;

#[cfg(test)]
mod tests;

/// `Cloud` in `clouds_field.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct CloudRow {
    sun: Vec3,
    thick: f32,
    shift: Vec2,
    size: f32,
    age: f32,
    edge: f32,
    mean: f32,
    high: f32,
    round: f32,
    tall: f32,
    top: f32,
    cell: f32,
    tile: f32,
    lumps_at: Vec3,
    ahead: f32,
    lean: Vec2,
    rough: f32,
    sun_reach: f32,
    sun_middle: Vec2,
    turn: u32,
    slot: u32,
    first_row: u32,
    pad: [u32; 3],
}

const _: () = assert!(size_of::<CloudRow>() == 128);

/// The Sun is never lower than this over the clouds, or its light would go through more of them than the grid has.
const LOWEST: f32 = 0.1;
/// How far it is until the clouds repeat, in units of the largest ones.
const PERIOD: f32 = 20.48;

/// How much detail the clouds have.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Detail {
    /// Cells of a grid for light: on each side, and in height for each of both grids.
    cells: u32,
    high: u32,
    /// Pixels on a side: of the plan from above, of the map of sunlight, and of the picture of half the sky.
    plan: u32,
    sun: u32,
    dome: u32,
}

impl Detail {
    const FULL: Self = Self {
        cells: 128,
        high: 20,
        plan: 1024,
        sun: 512,
        dome: 1536,
    };
    /// For devices that are no graphics cards.
    const LESS: Self = Self {
        cells: 32,
        high: 8,
        plan: 256,
        sun: 128,
        dome: 384,
    };

    fn of(gpu: &GpuContext) -> Self {
        if gpu.adapter_info.device_type == wgpu::DeviceType::Cpu {
            Self::LESS
        } else {
            Self::FULL
        }
    }

    fn source(self) -> String {
        let Self {
            cells,
            high,
            plan,
            sun,
            dome,
        } = self;
        format!(
            "const PI = 3.14159265358979;\nconst CELLS = {cells}.0;\nconst HIGH = {high}.0;\n\
             const PLAN_SIDE = {plan}u;\nconst SUN_SIDE = {sun}u;\nconst DOME_SIDE = {dome}u;\n"
        )
    }

    /// How many numbers a picture has with its map of shadows, each with 8 bytes.
    fn picture(self) -> u32 {
        self.sun * self.sun + self.dome * self.dome
    }
}

const LUMPS_SIDE: u32 = 128;
const SUN_LAYERS: u32 = 22;

/// What drops do with light, in the numbers that the shaders need.
#[derive(Clone, Debug)]
pub(crate) struct Bends {
    /// `drops` in `clouds_field.wgsl`.
    table: Vec<f32>,
    /// The part of scattered light that counts as not scattered, and what is left of the first two orders of the rest.
    ahead: f32,
    lean: Vec2,
}

/// How many orders of spherical harmonics the grids have.
const KEPT: usize = 3;
const FOLDS: usize = 48;
const FOLD_ANGLES: usize = 128;
const DEEPEST: f64 = 100.0;

/// What drops send to angles from 35° on, every 10°, for light that bends by small angles before and after it. It is a
/// fit: with it, even sheets with depths of 1, 4 and 16 are as bright as for random walks, on both sides and for all
/// heights of the Sun. It is for the drops of `air::clouds`.
const TURNS_FROM: f64 = 35.0;
const TURNS: [f64; 15] = [
    0.145, 0.082, 0.046, 0.0245, 0.0122, 0.0065, 0.0043, 0.0037, 0.0047, 0.0076, 0.0130, 0.0195,
    0.0163, 0.0155, 0.0172,
];

impl Bends {
    /// `once` is the light of drops for the shaders, 512 numbers.
    ///
    /// Light with a small angle to its way is as far along as light that goes straight on. Then each order of
    /// Legendre's polynomials gets less by itself: after a depth t, it is e to the power of -t (1 - m), where m is
    /// what one scattering leaves of it (Goudsmit and Saunderson 1940). A path meets drops in one order, so the light
    /// of all paths is shared between all places where one of its angles may be: the table has it over t. The lowest
    /// orders are the light on the grids: of them, only light that wasn't scattered in their sense is here, and what
    /// one scattering makes of it. For larger angles, `TURNS` is better.
    pub fn new(drops: &Drops, once: &Spread) -> Self {
        let moments = drops.glow_550.moments(400);
        let ahead = moments[KEPT];
        let mut table = once.table.clone();
        for fold in 0..FOLDS {
            let depth = libm::expm1(libm::log1p(DEEPEST) * fold as f64 / (FOLDS - 1) as f64);
            // All without a factor of e to the power of -t (1 - ahead), which the shader puts back.
            let straight = libm::exp(-depth * ahead);
            let all_ways = |power: f64| {
                if depth < 1e-6 {
                    power + ahead
                } else {
                    (libm::exp(power * depth) - straight) / depth
                }
            };
            let shares: Vec<f64> = moments
                .iter()
                .enumerate()
                .map(|(l, moment)| {
                    let some = if l < KEPT {
                        moment - ahead + all_ways(0.0)
                    } else {
                        all_ways(moment - ahead)
                    };
                    (2 * l + 1) as f64 / (4.0 * PI) * (some - moment * straight)
                })
                .collect();
            for angle in 0..FOLD_ANGLES {
                let part = angle as f64 / (FOLD_ANGLES - 1) as f64;
                let x = libm::cos(PI * part * part);
                let (mut before, mut now, mut sum) = (0.0, 1.0, 0.0);
                for (l, share) in shares.iter().enumerate() {
                    let l = l as f64;
                    sum += share * now;
                    (before, now) = (now, ((2.0 * l + 1.0) * x * now - l * before) / (l + 1.0));
                }
                let degrees = 180.0 * part * part;
                let at = ((degrees - TURNS_FROM) / 10.0).clamp(0.0, (TURNS.len() - 1) as f64);
                let i = (at as usize).min(TURNS.len() - 2);
                let of = at - i as f64;
                let turns =
                    libm::exp(libm::log(TURNS[i]) * (1.0 - of) + libm::log(TURNS[i + 1]) * of);
                // The part that was scattered once, as the shader reads it.
                let seen =
                    f64::from(once.table[angle * (once.table.len() - 1) / (FOLD_ANGLES - 1)]);
                let far = ((degrees - 25.0) / 15.0).clamp(0.0, 1.0);
                table.push((sum + far * (turns - seen * straight - sum)) as f32);
            }
        }
        Self {
            table,
            ahead: ahead as f32,
            lean: Vec2::from_array([1, 2].map(|l| ((moments[l] - ahead) / (1.0 - ahead)) as f32)),
        }
    }
}

impl CloudRow {
    /// What the shaders need for a layer.
    fn new(layer: &Layer, bends: &Bends, detail: Detail) -> Self {
        let clouds = &layer.clouds;
        let size = clouds.size.max(1.0);
        let tall = clouds.tall.max(1.0);
        // Clouds that rise higher than this are rare, and lose their tops.
        let most = ((3.0 - layer.edge) / layer.mean).max(1.0);
        let top = tall * libm::powf(most, 0.6);
        let mut sun = layer.source;
        if sun.y.abs() < LOWEST {
            // Once the Earth hides the Sun, its light comes from below.
            let dip = (2.0 * layer.high / layer.round).sqrt();
            sun.y = if sun.y > -0.5 * dip { LOWEST } else { -LOWEST };
        }
        let sun = sun.normalize_or(Vec3::Y);
        let cells = detail.cells as f32;
        let cell = PERIOD * size / (4.0 * cells);
        let slant = Vec2::new(sun.x, sun.z) / sun.y;
        let tile = PERIOD * size / 34.0;
        // Lumps go up slowly, as warm air does, and repeat.
        let lumps = Vec3::new(-clouds.drift.x, -1000.0 * clouds.age, -clouds.drift.y) / tile;
        Self {
            sun,
            thick: clouds.depth / (0.6 * libm::powf(tall, 5.0 / 3.0)),
            shift: -clouds.drift,
            size,
            age: clouds.age,
            edge: layer.edge,
            mean: layer.mean,
            high: 1000.0 * layer.high,
            round: 1000.0 * layer.round,
            tall,
            top,
            cell,
            tile,
            lumps_at: lumps - lumps.floor(),
            ahead: bends.ahead,
            lean: bends.lean,
            rough: 0.8 / layer.mean,
            sun_reach: 0.5 * cells * cell + 0.5 * top * slant.length(),
            sun_middle: -0.5 * top * slant,
            turn: 0,
            slot: 0,
            first_row: 0,
            pad: [0; 3],
        }
    }

    /// The same without what only the wind and the hour change.
    fn kind(&self) -> [f32; 6] {
        [
            self.thick, self.size, self.edge, self.mean, self.high, self.tall,
        ]
    }

    /// Whether these clouds are so different from others that one can't become the other in a second.
    fn is_far_from(&self, other: &Self) -> bool {
        let mut pairs = self.kind().into_iter().zip(other.kind());
        pairs.any(|(a, b)| (a - b).abs() > 0.2 * a.abs().max(b.abs()).max(0.5))
            || self.sun.dot(other.sun) < 0.98
            || self.shift.distance(other.shift) > 0.2 * self.size
            || (self.age - other.age).abs() > 0.05
    }
}

/// `Shown` in `scape.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct ShownRow {
    wind: Vec2,
    slant: Vec2,
    middle: Vec2,
    reach: f32,
    first: u32,
}

/// `Scape` in `scape.wgsl` without its numbers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct ScapeRow {
    on: u32,
    side: u32,
    shade_side: u32,
    map: u32,
    blend: f32,
    high: f32,
    period: f32,
    small: f32,
    shown: [ShownRow; 2],
    pad: [[f32; 4]; 10],
}

/// The numbers may be bound without the head, so it is as long as a binding has to be moved.
const HEAD: usize = size_of::<ScapeRow>();
const _: () = assert!(HEAD == 256);

/// The textures and buffers, by their numbers in the shaders.
struct Stores {
    cloud: wgpu::Buffer,
    clamped: wgpu::Sampler,
    repeated: wgpu::Sampler,
    lumps: wgpu::TextureView,
    plan: wgpu::TextureView,
    sunshine: wgpu::TextureView,
    cells: wgpu::TextureView,
    /// Light that was scattered often, now and one order before.
    often: [[wgpu::TextureView; 4]; 2],
    drops: wgpu::Buffer,
    shown: wgpu::Buffer,
}

/// A program with all that it uses.
struct Pass {
    pipeline: wgpu::ComputePipeline,
    /// Two, if it goes back and forth between textures.
    groups: Vec<wgpu::BindGroup>,
}

impl Pass {
    fn new(
        gpu: &GpuContext,
        module: &wgpu::ShaderModule,
        entry: &str,
        groups: &[Vec<(u32, wgpu::BindingResource<'_>)>],
    ) -> Self {
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
        let groups = groups
            .iter()
            .map(|entries| {
                let entries: Vec<_> = entries
                    .iter()
                    .map(|(binding, resource)| wgpu::BindGroupEntry {
                        binding: *binding,
                        resource: resource.clone(),
                    })
                    .collect();
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(entry),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                })
            })
            .collect();
        Self { pipeline, groups }
    }

    fn run(&self, encoder: &mut wgpu::CommandEncoder, group: usize, count: [u32; 3]) {
        self.run_timed(encoder, group, count, None);
    }

    fn run_timed(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        group: usize,
        count: [u32; 3],
        times: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("clouds"),
            timestamp_writes: times,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.groups[group % self.groups.len()], &[]);
        pass.dispatch_workgroups(count[0], count[1], count[2]);
    }
}

pub(crate) struct Cloudscape {
    detail: Detail,
    bends: Bends,
    /// Pixels on a side of the map for light.
    map_side: u32,
    stores: Stores,
    make_lumps: Pass,
    make_plan: Pass,
    make_sunshine: Pass,
    make_cells: Pass,
    gather: Pass,
    make_shade: Pass,
    see: Pass,
    has_lumps: bool,
    /// Which of both sets of grids comes next.
    turn: u32,
    /// The clouds of each picture, and those of the picture that is being made.
    pictures: [CloudRow; 3],
    /// Which pictures are shown, the older one first. The third one is being made.
    shown: [usize; 2],
    /// The next step of the picture that is being made.
    step: u32,
    /// How many more pictures it takes until the light has settled.
    unsettled: u32,
    blend: f32,
}

/// Makes the map of the sky for light, from all that rays from the eye see.
pub(crate) struct LightMap {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    map: wgpu::Buffer,
}

impl LightMap {
    pub fn new(gpu: &GpuContext, stage: &Stage, side: u32) -> Self {
        let label = "light-scape-map";
        let own = layout(gpu, label, &[(0, Kind::Write)]);
        let source = stage.source() + include_str!("shaders/scape_map.wgsl");
        let pipeline = stage.pipeline(gpu, &own, &module(gpu, label, source), "make_map");
        let map = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: 16 * u64::from(side * side),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &own,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: map.as_entire_binding(),
            }],
        });
        Self {
            pipeline,
            group,
            map,
        }
    }

    pub fn run(&self, encoder: &mut wgpu::CommandEncoder, stage: &Stage, scape: &Cloudscape) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("light-scape-map"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        stage.bind(&mut pass);
        let groups = scape.map_side.div_ceil(8);
        pass.dispatch_workgroups(groups, groups, 1);
        drop(pass);
        encoder.copy_buffer_to_buffer(
            &self.map,
            0,
            &scape.stores.shown,
            HEAD as u64 + 8 * 3 * u64::from(scape.detail.picture()),
            self.map.size(),
        );
    }
}

/// The clouds of a sky, if they have a depth.
pub(crate) fn deep(fine: Option<&Fine>) -> Option<(&Fine, &Layer)> {
    let fine = fine?;
    let layer = fine.layer.as_ref()?;
    (layer.clouds.tall > 0.0).then_some((fine, layer))
}

/// The steps of a picture: each takes about half a millisecond at most on a fast graphics card.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    Plan,
    Sunshine(u32),
    Cells(u32),
    Gather(u32),
    Shade,
    See(u32),
}

/// In how many parts the steps are done.
const SUN_PARTS: u32 = 4;
const CELL_PARTS: u32 = 5;
const GATHER_PARTS: u32 = 10;
const SEE_PARTS: u32 = 20;
/// How often light is gathered for each picture, each time for half of the cells.
const GATHERS: u32 = 2;
/// How often it is gathered before the first picture, and after sudden changes.
const GATHERS_FIRST: u32 = 96;
const GATHERS_AGAIN: u32 = 12;

impl Step {
    fn all(gathers: u32) -> impl Iterator<Item = Self> {
        [Self::Plan]
            .into_iter()
            .chain((0..SUN_PARTS).map(Self::Sunshine))
            .chain((0..CELL_PARTS).map(Self::Cells))
            .chain((0..gathers).flat_map(|_| (0..GATHER_PARTS).map(Self::Gather)))
            .chain([Self::Shade])
            .chain((0..SEE_PARTS).map(Self::See))
    }

    /// Whether another step can be done in the same frame.
    fn is_quick(self) -> bool {
        matches!(self, Self::Plan | Self::Shade)
    }
}

/// Part `part` of `parts` of a length that is counted in groups of `group`: its first group, and how many there are.
fn part_of(length: u32, group: u32, part: u32, parts: u32) -> (u32, u32) {
    let groups = length.div_ceil(group);
    let from = groups * part / parts;
    (from, groups * (part + 1) / parts - from)
}

fn source(detail: Detail) -> String {
    [
        &detail.source(),
        include_str!("shaders/lumps.wgsl"),
        include_str!("shaders/clouds_field.wgsl"),
        include_str!("shaders/clouds_make.wgsl"),
    ]
    .concat()
}

impl Cloudscape {
    pub fn new(gpu: &GpuContext, bends: &Bends, map_side: u32) -> Self {
        let detail = Detail::of(gpu);
        let device = &gpu.device;
        let texture = |label, [x, y, z]: [u32; 3], solid: bool, format| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: x,
                    height: y,
                    depth_or_array_layers: z,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: if solid {
                    wgpu::TextureDimension::D3
                } else {
                    wgpu::TextureDimension::D2
                },
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
            texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(if solid {
                    wgpu::TextureViewDimension::D3
                } else {
                    wgpu::TextureViewDimension::D2Array
                }),
                ..Default::default()
            })
        };
        let buffer = |label, bytes: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes as u64,
                usage: usage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let sampler = |label, address| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                address_mode_u: address,
                address_mode_v: address,
                address_mode_w: address,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            })
        };
        let numbers = wgpu::TextureFormat::Rgba16Float;
        let grid = |label| {
            texture(
                label,
                [detail.cells, detail.cells, 2 * detail.high],
                true,
                numbers,
            )
        };
        let stores = Stores {
            cloud: buffer("clouds", size_of::<CloudRow>(), wgpu::BufferUsages::UNIFORM),
            clamped: sampler("clouds", wgpu::AddressMode::ClampToEdge),
            repeated: sampler("clouds-lumps", wgpu::AddressMode::Repeat),
            lumps: texture(
                "clouds-lumps",
                [LUMPS_SIDE; 3],
                true,
                wgpu::TextureFormat::Rgba8Unorm,
            ),
            plan: texture("clouds-plan", [detail.plan, detail.plan, 2], false, numbers),
            sunshine: texture(
                "clouds-sunshine",
                [detail.sun, detail.sun, SUN_LAYERS],
                false,
                numbers,
            ),
            cells: grid("clouds-cells"),
            often: [0, 1].map(|_| [0; 4].map(|_| grid("clouds-often"))),
            drops: buffer(
                "clouds-drops",
                4 * bends.table.len(),
                wgpu::BufferUsages::STORAGE,
            ),
            shown: buffer(
                "clouds-shown",
                HEAD + 8 * (3 * detail.picture() + 2 * map_side * map_side) as usize,
                wgpu::BufferUsages::STORAGE,
            ),
        };
        gpu.queue
            .write_buffer(&stores.drops, 0, bytemuck::cast_slice(&bends.table));
        let module = module(gpu, "clouds", source(detail));
        let view = wgpu::BindingResource::TextureView;
        let all = |out: usize| -> Vec<(u32, wgpu::BindingResource<'_>)> {
            vec![
                (0, stores.cloud.as_entire_binding()),
                (1, wgpu::BindingResource::Sampler(&stores.clamped)),
                (2, wgpu::BindingResource::Sampler(&stores.repeated)),
                (3, view(&stores.lumps)),
                (4, view(&stores.plan)),
                (5, view(&stores.sunshine)),
                (6, view(&stores.cells)),
                (7, view(&stores.often[1 - out][0])),
                (8, view(&stores.often[1 - out][1])),
                (9, stores.drops.as_entire_binding()),
                (12, view(&stores.often[out][0])),
                (13, view(&stores.often[out][1])),
                (
                    14,
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &stores.shown,
                        offset: HEAD as u64,
                        size: None,
                    }),
                ),
                (15, view(&stores.often[1 - out][2])),
                (16, view(&stores.often[1 - out][3])),
                (17, view(&stores.often[out][2])),
                (18, view(&stores.often[out][3])),
            ]
        };
        let with = |used: &[u32], outs: &[usize]| -> Vec<Vec<(u32, wgpu::BindingResource<'_>)>> {
            outs.iter()
                .map(|out| {
                    let mut some = all(*out);
                    some.retain(|(binding, _)| used.contains(binding));
                    some
                })
                .collect()
        };
        let pass = |entry, groups: &[_]| Pass::new(gpu, &module, entry, groups);
        let mut plan = with(&[0], &[0]);
        plan[0].push((11, view(&stores.plan)));
        let mut sunshine = with(&[0, 1, 2, 3, 4], &[0]);
        sunshine[0].push((11, view(&stores.sunshine)));
        let mut cells = with(&[0, 1, 2, 3, 4, 5], &[0]);
        cells[0].push((12, view(&stores.cells)));
        Self {
            detail,
            bends: bends.clone(),
            map_side,
            make_lumps: pass("make_lumps", &[vec![(10, view(&stores.lumps))]]),
            make_plan: pass("make_plan", &plan),
            make_sunshine: pass("make_sunshine", &sunshine),
            make_cells: pass("make_cells", &cells),
            gather: pass(
                "gather",
                &with(&[0, 2, 6, 7, 8, 12, 13, 15, 16, 17, 18], &[0, 1]),
            ),
            make_shade: pass("make_shade", &with(&[0, 5, 14], &[0])),
            see: pass(
                "see",
                &with(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 14, 15, 16], &[0, 1]),
            ),
            stores,
            has_lumps: false,
            turn: 0,
            pictures: [CloudRow::zeroed(); 3],
            shown: [0; 2],
            step: 0,
            unsettled: 0,
            blend: 1.0,
        }
    }

    /// What is shown, for `scape` in the shaders of a stage.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.stores.shown
    }

    pub fn map_side(&self) -> u32 {
        self.map_side
    }

    /// Show the clouds of this moment, and do one more step of the next picture. The first time, and when they are
    /// all different, everything is done at once. Returns whether the map for light needs to be made again, which is
    /// every fourth time while something changes. `changed` says whether the sky is another one.
    pub fn follow(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        layer: &Layer,
        peak: f32,
        changed: bool,
    ) -> bool {
        let now = CloudRow::new(layer, &self.bends, self.detail);
        let first = !self.has_lumps;
        if first || now.is_far_from(&self.pictures[self.shown[1]]) {
            self.whole(
                gpu,
                encoder,
                &now,
                if first { GATHERS_FIRST } else { GATHERS_AGAIN },
            );
        } else if !self.one_step(gpu, encoder, &now) && !changed {
            return false;
        }
        let head = ScapeRow {
            on: 1,
            side: self.detail.dome,
            shade_side: self.detail.sun,
            map: 3 * self.detail.picture(),
            blend: self.blend,
            high: now.high,
            period: PERIOD * now.size,
            small: (1.0 - peak) / (1.0 - self.bends.ahead),
            shown: self.shown.map(|slot| {
                let row = &self.pictures[slot];
                ShownRow {
                    wind: row.shift - now.shift,
                    slant: Vec2::new(row.sun.x, row.sun.z) / row.sun.y,
                    middle: row.sun_middle,
                    reach: row.sun_reach,
                    first: slot as u32 * self.detail.picture(),
                }
            }),
            ..ScapeRow::default()
        };
        gpu.record_write(encoder, &self.stores.shown, &[head]);
        self.step.is_multiple_of(4)
    }

    /// Returns whether there was anything to do.
    fn one_step(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        now: &CloudRow,
    ) -> bool {
        let making = self.making();
        let steps = Step::all(GATHERS).count() as u32;
        if self.step == 0 {
            if *now != self.pictures[self.shown[1]] {
                self.unsettled = GATHERS_FIRST / GATHERS;
            }
            if self.unsettled == 0 {
                // Nothing moves. The last picture gets shown fully.
                let was = self.blend;
                self.blend = (was + 1.0 / steps as f32).min(1.0);
                return self.blend != was;
            }
            self.pictures[making] = *now;
        }
        let row = self.pictures[making];
        for step in Step::all(GATHERS).skip(self.step as usize) {
            self.run(gpu, encoder, &row, making, step);
            self.step += 1;
            if !step.is_quick() {
                break;
            }
        }
        self.blend = self.step as f32 / steps as f32;
        if self.step == steps {
            self.shown = [self.shown[1], making];
            self.step = 0;
            self.unsettled -= 1;
            self.blend = 0.0;
        }
        true
    }

    /// Which picture nobody sees.
    fn making(&self) -> usize {
        (0..3).find(|slot| !self.shown.contains(slot)).unwrap_or(0)
    }

    /// Do everything at once.
    fn whole(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cloud: &CloudRow,
        gathers: u32,
    ) {
        if !self.has_lumps {
            self.make_lumps.run(encoder, 0, [LUMPS_SIDE / 4; 3]);
            self.has_lumps = true;
        }
        let slot = self.making();
        for step in Step::all(gathers) {
            self.run(gpu, encoder, cloud, slot, step);
        }
        self.pictures[slot] = *cloud;
        self.shown = [slot; 2];
        self.step = 0;
        self.blend = 1.0;
        self.unsettled = GATHERS_FIRST / GATHERS;
    }

    fn run(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cloud: &CloudRow,
        slot: usize,
        step: Step,
    ) {
        let detail = self.detail;
        let mut row = CloudRow {
            turn: self.turn,
            slot: slot as u32,
            ..*cloud
        };
        let layers = 2 * detail.high;
        let (from, count) = match step {
            Step::Plan | Step::Shade => (0, 0),
            Step::Sunshine(part) => part_of(detail.sun, 8, part % 2, 2),
            Step::Cells(part) => part_of(layers, 4, part, CELL_PARTS),
            Step::Gather(part) => part_of(layers, 4, part, GATHER_PARTS),
            Step::See(part) => part_of(detail.dome, 8, part, SEE_PARTS),
        };
        row.first_row = match step {
            Step::Cells(_) | Step::Gather(_) => 4 * from,
            Step::See(_) => 8 * from,
            Step::Sunshine(part) => 8 * from + part / 2,
            _ => 0,
        };
        gpu.record_write(encoder, &self.stores.cloud, &[row]);
        let [cells, plan, sun, dome] = [
            detail.cells / 4,
            detail.plan / 8,
            detail.sun / 8,
            detail.dome / 8,
        ];
        let group = self.turn as usize;
        match step {
            Step::Plan => self.make_plan.run(encoder, 0, [plan, plan, 2]),
            Step::Sunshine(_) => self.make_sunshine.run(encoder, 0, [sun, count, 1]),
            Step::Cells(_) => self.make_cells.run(encoder, 0, [cells, cells, count]),
            Step::Gather(part) => {
                self.gather.run(encoder, group, [cells, cells, count]);
                self.turn += u32::from(part + 1 == GATHER_PARTS);
            }
            Step::Shade => self.make_shade.run(encoder, 0, [sun, sun, 1]),
            Step::See(_) => self.see.run(encoder, group, [dome, count, 1]),
        }
    }
}
