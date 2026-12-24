//! The tree and the lists on the GPU, and the passes that fill them.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_gpu::{GpuContext, PrefixSum, RadixSort, prelude};
use wgpu::util::DeviceExt as _;

use super::expansions::Series;
use super::{Programs, Shared, Stage};

/// Most bodies in a node of the lowest plane.
pub const LEAF: u32 = 32;

/// Most nodes that one thread goes through, `ENOUGH` in `multipoles.wgsl`.
const ENOUGH: u32 = 128;

/// Each plane allows this many times as many bodies in a node as the one below, as a power of 2.
const GROWTH: u32 = 2;

/// There are as many planes as it takes until the highest needs no more nodes than about this.
const TOP: u32 = 256;

/// The first numbers in the buffer `tree`, as in `many.wgsl`.
pub const FAILED: usize = 16;
pub const STEPS: usize = 17;
const NEEDED_NODES: usize = 32;
const NEEDED_LIST: usize = 48;
pub const HEADER: usize = 64;

/// `Plane` in `tree.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PlaneUniform {
    number: u32,
    first: u32,
    below: u32,
    above: u32,
    room: u32,
    room_below: u32,
    list_room: u32,
    team: u32,
}

const _: () = assert!(size_of::<PlaneUniform>() == 32);

/// How many nodes and pairs of nodes there is room for on each plane, from the lowest up.
#[derive(Clone, Debug, PartialEq)]
pub struct Rooms(Vec<Room>);

#[derive(Clone, Copy, Debug, PartialEq)]
struct Room {
    nodes: u32,
    list: u32,
}

impl Rooms {
    /// A guess for `count` bodies.
    pub fn guess<D: Dim>(count: u32) -> Self {
        let mut rooms = Vec::new();
        let mut largest = LEAF;
        loop {
            // About twice as many as there would be if all were full.
            let nodes = (count / largest).saturating_mul(3).saturating_add(64);
            let nodes = nodes.min(count);
            let near = if D::AXES == 2 { 16 } else { 40 };
            rooms.push(Room {
                nodes,
                list: nodes.saturating_mul(near).max(1024),
            });
            if count / largest <= TOP / 2 {
                return Self(rooms);
            }
            largest <<= GROWTH;
        }
    }

    /// Room for what the start of the buffer `tree` says is needed, and half as much again. Unless
    /// it should be `tight`, there is never less than before.
    pub fn for_needs(&self, count: u32, header: &[u32], tight: bool) -> Self {
        let rooms = self.0.iter().enumerate().map(|(i, room)| {
            let some_more = |needed: u32| needed.saturating_add(needed / 2).saturating_add(64);
            let nodes = some_more(header[NEEDED_NODES + i]);
            let list = some_more(header[NEEDED_LIST + i]);
            Room {
                nodes: if tight { nodes } else { nodes.max(room.nodes) }.min(count),
                list: if tight { list } else { list.max(room.list) },
            }
        });
        Self(rooms.collect())
    }

    /// The largest buffer, in bytes.
    pub fn largest_buffer<D: Dim>(&self, order: u32) -> u64 {
        let terms = Series::new::<D>(order).len() as u64;
        // The root, and one more on each plane for the end.
        let nodes: u64 = self.0.iter().map(|room| u64::from(room.nodes) + 1).sum();
        // The helpers of the lowest plane need as much as 4 bodies for each entry of its list.
        let lists = self.0.iter().map(|room| u64::from(room.list) * 4);
        lists
            .chain([(nodes + 2) * (4 * terms).max(32) + 4 * HEADER as u64])
            .max()
            .unwrap_or(0)
    }
}

/// How many threads can add up this many numbers each in the memory of a workgroup, which is at
/// least 16 KiB everywhere.
fn threads(terms: u32) -> u32 {
    if terms <= 60 { 64 } else { 32 }
}

/// How many of them should work on each node of a plane. They get in each other's way a little,
/// so there are only as many as it takes to keep a graphics card busy.
fn team(gpu: &GpuContext, nodes: u32, threads: u32) -> u32 {
    if gpu.adapter_info.device_type == wgpu::DeviceType::Cpu {
        // It has few threads, and is slow to let them wait for each other.
        return 1;
    }
    const BUSY: u32 = 1 << 16;
    let team = (BUSY / nodes).clamp(8, threads);
    // A power of 2, and not more groups than there can be.
    let most = (u64::from(threads) * 65_535 / (u64::from(nodes) + 1)) as u32;
    1 << team.min(most.max(1)).ilog2()
}

/// Finds the forces with multipoles.
pub struct Tree {
    pub rooms: Rooms,
    order: u32,
    /// How many numbers there are for each node.
    terms: u32,
    programs: Programs,
    sort: RadixSort,
    sum: PrefixSum,
    /// What to run before the sort, and after it.
    before: Vec<Stage>,
    after: Vec<Work>,
    /// The first bytes of this say how it went.
    pub header: wgpu::Buffer,
}

/// The functions in the shaders that a tree uses.
const ENTRIES: [&str; 18] = [
    "bounds",
    "bounds_of_all",
    "find_keys",
    "gather",
    "find_levels",
    "mark",
    "begin_nodes",
    "gather_leaves",
    "gather_nodes",
    "interact",
    "write_list",
    "check_list",
    "count_helpers",
    "send_helpers",
    "give_help",
    "come_near",
    "take_help",
    "finish",
];

enum Work {
    Stage(Stage),
    Sum(PrefixSum),
}

/// Buffers of one plane.
struct Plane {
    uniform: wgpu::Buffer,
    room: u32,
    room_below: u32,
    rank: wgpu::Buffer,
    list_starts: wgpu::Buffer,
    list: wgpu::Buffer,
}

impl Tree {
    pub fn new<D: Dim>(gpu: &GpuContext, shared: &Shared, order: u32, rooms: Rooms) -> Self {
        let count = shared.count;
        let axes = D::AXES as u32;
        // `f32` has 24 bits of its own, and three times 21 fit in a key.
        let bits = if axes == 2 { 24 } else { 21 };
        let sort = RadixSort::new(gpu, count, bits * axes);
        let series = Series::new::<D>(order);
        let source = [
            &prelude::<D>(),
            super::vectors::<D>(),
            include_str!("../shaders/many.wgsl"),
            &format!(
                "const BITS: u32 = {bits}u;\nconst GROWTH: u32 = {GROWTH}u;\n\
                 const THREADS: u32 = {}u;\n",
                threads(series.len() as u32)
            ),
            include_str!("../shaders/tree.wgsl"),
            include_str!("../shaders/multipoles.wgsl"),
            &series.wgsl(),
        ]
        .concat();
        // Nothing is ever summed there. It is for making others.
        let sum = PrefixSum::new(gpu, &gpu.storage_buffer("nothing", 1), 1);
        let mut tree = Self {
            rooms: Rooms(Vec::new()),
            order,
            terms: series.len() as u32,
            programs: Programs::new(gpu, &source, &ENTRIES),
            sort,
            sum,
            before: Vec::new(),
            after: Vec::new(),
            header: gpu.storage_buffer("tree", HEADER as u32),
        };
        tree.set_rooms(gpu, shared, rooms);
        tree
    }

    /// Start over with other rooms.
    pub fn set_rooms(&mut self, gpu: &GpuContext, shared: &Shared, rooms: Rooms) {
        let (count, terms, sort) = (shared.count, self.terms, &self.sort);
        let threads = threads(terms);
        let planes = rooms.0.len();
        // Every plane has one slot more, for where its last node ends. The root comes last.
        let slots: u32 = rooms.0.iter().map(|room| room.nodes + 1).sum::<u32>() + 2;
        let buffer = |label: &str, len: u32| gpu.storage_buffer(label, len);
        let tree = buffer("tree", HEADER as u32 + slots);
        let starts = buffer("tree-starts", slots);
        let boxes = buffer("tree-boxes", slots * 8);
        let moments = buffer("tree-moments", slots * terms);
        let locals = buffer("tree-locals", slots * terms);
        let levels = buffer("tree-levels", count);
        let blocks = buffer("tree-blocks", count.div_ceil(1024) * 8);
        let space = buffer("tree-space", 4);

        let root = Room { nodes: 1, list: 1 };
        let mut first = 0;
        let mut below = 0;
        let mut room_below = count;
        let mut all: Vec<Plane> = Vec::new();
        for (number, room) in rooms.0.iter().chain([&root]).enumerate() {
            let uniform = PlaneUniform {
                number: number as u32,
                first,
                below,
                above: first + room.nodes + 1,
                room: room.nodes,
                room_below,
                list_room: room.list,
                team: team(gpu, room.nodes, threads),
            };
            let list_starts = buffer("tree-list-starts", room.nodes + 1);
            let list = buffer("tree-list", room.list);
            if number == planes {
                // The root is on its own list.
                gpu.queue
                    .write_buffer(&list_starts, 0, bytemuck::cast_slice(&[0_u32, 1]));
                gpu.queue
                    .write_buffer(&list, 0, bytemuck::cast_slice(&[first]));
            }
            all.push(Plane {
                uniform: gpu
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("tree-plane"),
                        contents: bytemuck::bytes_of(&uniform),
                        usage: wgpu::BufferUsages::UNIFORM,
                    }),
                room: room.nodes,
                room_below,
                rank: buffer("tree-rank", room_below + 1),
                list_starts,
                list,
            });
            below = first;
            first += room.nodes + 1;
            room_below = room.nodes;
        }

        let stage = |entry: &str, groups: u32, buffers: &[(u32, &wgpu::Buffer)]| {
            self.programs.stage(gpu, entry, groups, buffers)
        };
        let settings = &shared.settings;
        let bodies = count.div_ceil(256);
        let moving = [
            (0, settings),
            (18, &shared.places),
            (20, &shared.velocities),
            (21, &shared.accelerations),
        ];
        let before = vec![
            stage(
                "bounds",
                count.div_ceil(1024),
                &stage_buffers(&moving, &[(22, &blocks)]),
            ),
            stage("bounds_of_all", 1, &[(22, &blocks), (23, &space)]),
            stage(
                "find_keys",
                bodies,
                &stage_buffers(&moving, &[(23, &space), (3, sort.keys())]),
            ),
        ];
        let gather = [
            (19, &shared.masses),
            (17, sort.order()),
            (2, &shared.bodies),
        ];
        let mut after = vec![
            Work::Stage(stage("gather", bodies, &stage_buffers(&moving, &gather))),
            Work::Stage(stage(
                "find_levels",
                bodies,
                &[(0, settings), (3, sort.sorted_keys()), (4, &levels)],
            )),
        ];
        for (number, plane) in all.iter().enumerate() {
            let groups = (plane.room_below + 1).div_ceil(256);
            after.push(Work::Stage(stage(
                "mark",
                groups,
                &[
                    (0, settings),
                    (1, &plane.uniform),
                    (4, &levels),
                    (5, &starts),
                    (6, &tree),
                    (7, &plane.rank),
                ],
            )));
            after.push(Work::Sum(self.sum.another(
                gpu,
                &plane.rank,
                plane.room_below + 1,
            )));
            after.push(Work::Stage(stage(
                "begin_nodes",
                groups,
                &[
                    (0, settings),
                    (1, &plane.uniform),
                    (5, &starts),
                    (6, &tree),
                    (7, &plane.rank),
                ],
            )));
            let mut buffers = vec![(1, &plane.uniform), (6, &tree), (9, &boxes), (10, &moments)];
            let entry = if number == 0 {
                buffers.push((2, &shared.bodies));
                "gather_leaves"
            } else {
                "gather_nodes"
            };
            after.push(Work::Stage(stage(entry, plane.room.div_ceil(64), &buffers)));
        }
        for number in (0..planes).rev() {
            let (plane, above) = (&all[number], &all[number + 1]);
            // One more, for the end of the last list.
            let groups = (plane.room + 1).div_ceil(threads / team(gpu, plane.room, threads));
            let common = [
                (0, settings),
                (1, &plane.uniform),
                (6, &tree),
                (8, &above.rank),
                (9, &boxes),
                (12, &above.list_starts),
                (13, &above.list),
                (14, &plane.list_starts),
            ];
            after.push(Work::Stage(stage(
                "interact",
                groups,
                &stage_buffers(&common, &[(10, &moments), (11, &locals)]),
            )));
            after.push(Work::Sum(self.sum.another(
                gpu,
                &plane.list_starts,
                plane.room + 1,
            )));
            after.push(Work::Stage(stage(
                "write_list",
                groups,
                &stage_buffers(&common, &[(15, &plane.list)]),
            )));
            after.push(Work::Stage(stage(
                "check_list",
                1,
                &[(1, &plane.uniform), (6, &tree), (14, &plane.list_starts)],
            )));
        }
        let leaves = &all[0];
        let list = rooms.0[0].list;
        let helpers = buffer("tree-helpers", leaves.room + 1);
        let helped = buffer("tree-helped", list.div_ceil(ENOUGH));
        let help = buffer("tree-help", list.div_ceil(ENOUGH) * LEAF * 4);
        let near = [
            (0, settings),
            (1, &leaves.uniform),
            (6, &tree),
            (14, &leaves.list_starts),
        ];
        let groups = (leaves.room + 1).div_ceil(64);
        after.push(Work::Stage(stage(
            "count_helpers",
            groups,
            &stage_buffers(&near[1..], &[(24, &helpers)]),
        )));
        after.push(Work::Sum(self.sum.another(gpu, &helpers, leaves.room + 1)));
        after.push(Work::Stage(stage(
            "send_helpers",
            groups,
            &stage_buffers(&near[1..3], &[(24, &helpers), (25, &helped)]),
        )));
        let entries = [(2, &shared.bodies), (15, &leaves.list)];
        after.push(Work::Stage(stage(
            "give_help",
            (list.div_ceil(ENOUGH) * LEAF).div_ceil(256),
            &[
                &near[..],
                &entries,
                &[(24, &helpers), (25, &helped), (26, &help)],
            ]
            .concat(),
        )));
        let bodies_near = [(7, &leaves.rank), (16, &shared.forces)];
        after.push(Work::Stage(stage(
            "come_near",
            bodies,
            &[
                &near[..],
                &entries,
                &bodies_near,
                &[(9, &boxes), (11, &locals)],
            ]
            .concat(),
        )));
        after.push(Work::Stage(stage(
            "take_help",
            bodies,
            &[
                &near[..3],
                &bodies_near,
                &[(24, &helpers), (25, &helped), (26, &help)],
            ]
            .concat(),
        )));
        after.push(Work::Stage(stage(
            "finish",
            bodies,
            &stage_buffers(
                &moving,
                &[
                    (2, &shared.bodies),
                    (6, &tree),
                    (16, &shared.forces),
                    (17, sort.order()),
                ],
            ),
        )));
        self.before = before;
        self.after = after;
        self.header = tree;
        self.rooms = rooms;
    }

    /// How many planes there are below the root.
    pub fn planes(&self) -> u32 {
        self.rooms.0.len() as u32
    }

    pub fn order(&self) -> u32 {
        self.order
    }

    /// Record one step.
    pub fn encode(&self, pass: &mut wgpu::ComputePass<'_>) {
        for stage in &self.before {
            stage.encode(pass);
        }
        self.sort.encode(pass);
        for work in &self.after {
            match work {
                Work::Stage(stage) => stage.encode(pass),
                Work::Sum(sum) => sum.encode(pass),
            }
        }
    }
}

fn stage_buffers<'a>(
    some: &[(u32, &'a wgpu::Buffer)],
    more: &[(u32, &'a wgpu::Buffer)],
) -> Vec<(u32, &'a wgpu::Buffer)> {
    [some, more].concat()
}
