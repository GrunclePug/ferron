//! The pressure that keeps as much air in every cell as there should be.
//!
//! Conjugate gradients, with a cycle through coarser and coarser grids to get a good direction
//! (multigrid). Cells of a coarser grid are blocks of finer ones, and its faces are as open as the
//! ones in them, so walls of any shape stay closed on every grid.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_gpu::{GpuContext, prelude, write_out_loops};

/// `Level` in `pressure.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Level {
    cells: [u32; 4],
    stored: [u32; 4],
    wide: [u32; 4],
    wraps: [u32; 4],
}

const _: () = assert!(size_of::<Level>() == 64);

/// How many times the coarsest grid is solved for the light and the dark cells.
const LAST_ROUNDS: u32 = 8;

/// Threads in a group along each axis.
pub fn group_size<D: Dim>() -> [u32; 3] {
    if D::AXES == 2 { [8, 8, 1] } else { [4, 4, 4] }
}

/// Names that the shaders of smoke use.
pub fn header<D: Dim>() -> String {
    let [x, y, z] = group_size::<D>();
    format!(
        "{}const GX = {x};\nconst GY = {y};\nconst GZ = {z};\n\
         fn own_part(id: vec3<u32>) -> UVec {{\n    return id.{};\n}}\n",
        prelude::<D>(),
        &"xyz"[..D::AXES]
    )
}

struct Steps {
    first: wgpu::BindGroup,
    relax_light: wgpu::BindGroup,
    relax_dark: wgpu::BindGroup,
    /// To and from the next grid. The last one has none.
    next: Option<[wgpu::BindGroup; 3]>,
    groups: [u32; 3],
    next_groups: [u32; 3],
}

/// A pass of the finest grid.
struct Pass {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    size: [u32; 3],
}

impl Pass {
    fn run(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        let [x, y, z] = self.size;
        pass.dispatch_workgroups(x, y, z);
    }
}

pub struct Pressure {
    /// What should be zero in the end: the caller writes how much more air should leave each
    /// cell than does, and what is left of that stays here.
    pub task: wgpu::Buffer,
    /// How open the low face of every cell is, for all grids. The caller writes the first one.
    pub faces: wgpu::Buffer,
    pub pressure: wgpu::Buffer,
    levels: Vec<Steps>,
    pipelines: Vec<wgpu::ComputePipeline>,
    sums: Vec<Pass>,
    add_left: Pass,
    find_mean: Pass,
    begin: Pass,
    add_answer: Pass,
    find_keep: Pass,
    turn: Pass,
    try_way: Pass,
    add_change: Pass,
    find_far: Pass,
    go: Pass,
}

/// The names of the pipelines for every grid, in the order of `Pressure::pipelines`.
const FIRST: usize = 0;
const LIGHT: usize = 1;
const DARK: usize = 2;
const GATHER: usize = 3;
const SPREAD: usize = 4;
const JOIN: usize = 5;

/// How many grids there are, and the values in all of them together.
fn plan<D: Dim>(cells: D::PerAxis<u32>, wraps: D::PerAxis<bool>, open: bool) -> (Vec<Level>, u32) {
    let mut levels = Vec::new();
    let mut start = 0;
    let mut own = [1; 3];
    let mut wide = [1; 3];
    for axis in 0..D::AXES {
        own[axis] = cells[axis];
    }
    loop {
        let mut level = Level {
            cells: [own[0], own[1], own[2], start],
            stored: [1; 4],
            wide: [wide[0], wide[1], wide[2], u32::from(open)],
            wraps: [0; 4],
        };
        for axis in 0..D::AXES {
            level.stored[axis] = own[axis] + u32::from(!wraps[axis]);
            level.wraps[axis] = u32::from(wraps[axis]);
        }
        start += level.stored[..3].iter().product::<u32>();
        levels.push(level);
        wide = [1; 3];
        for axis in 0..D::AXES {
            // Light and dark cells must stay apart where an axis wraps, so its cells stay even.
            if own[axis] > 1 && (!wraps[axis] || own[axis].is_multiple_of(4)) {
                wide[axis] = 2;
                own[axis] = own[axis].div_ceil(2);
            }
        }
        if wide == [1; 3] {
            return (levels, start);
        }
    }
}

/// How many values the solver keeps for all of its grids.
pub fn values<D: Dim>(cells: D::PerAxis<u32>, wraps: D::PerAxis<bool>) -> u32 {
    plan::<D>(cells, wraps, false).1
}

impl Pressure {
    /// `open` says that air can leave the box somewhere.
    pub fn new<D: Dim>(
        gpu: &GpuContext,
        cells: D::PerAxis<u32>,
        wraps: D::PerAxis<bool>,
        open: bool,
    ) -> Self {
        let source = write_out_loops(&(header::<D>() + include_str!("shaders/pressure.wgsl")));
        let (plan, all) = plan::<D>(cells, wraps, open);
        let count: u32 = plan[0].stored[..3].iter().product();
        let buffer = |label: &str, len: u32| gpu.storage_buffer(label, len);
        let x = buffer("pressure-answers", all);
        let task = buffer("pressure-tasks", all);
        let faces = buffer("pressure-faces", all * D::AXES as u32);
        let pressure = buffer("pressure", count);
        let way = buffer("pressure-way", count);
        let change = buffer("pressure-change", count);
        let mut parts = vec![count];
        for _ in 0..4 {
            parts.push(parts[parts.len() - 1].div_ceil(64));
        }
        let sums = buffer("pressure-sums", 2 * parts[1..].iter().sum::<u32>());
        let numbers = buffer("pressure-numbers", 6);
        let uniforms: Vec<_> = plan
            .iter()
            .map(|level| {
                let uniform = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pressure-level"),
                    size: size_of::<Level>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM,
                    mapped_at_creation: true,
                });
                uniform
                    .slice(..)
                    .get_mapped_range_mut()
                    .expect("the buffer is mapped when it is made")
                    .copy_from_slice(bytemuck::bytes_of(level));
                uniform.unmap();
                uniform
            })
            .collect();
        let group = |pipeline: &wgpu::ComputePipeline, level: usize, used: &[u32]| {
            let next = &uniforms[(level + 1).min(uniforms.len() - 1)];
            let every = [
                &uniforms[level],
                next,
                &x,
                &task,
                &faces,
                &pressure,
                &way,
                &change,
                &sums,
                &numbers,
            ];
            let used: Vec<_> = used.iter().map(|b| (*b, every[*b as usize])).collect();
            gpu.bind_group(pipeline, &used)
        };
        let [gx, gy, gz] = group_size::<D>();
        let blocks = |size: &[u32; 4]| {
            [
                size[0].div_ceil(gx),
                size[1].div_ceil(gy),
                size[2].div_ceil(gz),
            ]
        };
        let pipelines: Vec<_> = [
            "first",
            "relax_light",
            "relax_dark",
            "gather",
            "spread",
            "join_faces",
        ]
        .iter()
        .map(|entry| gpu.compute_pipeline(&source, entry))
        .collect();
        let levels = (0..plan.len())
            .map(|i| Steps {
                first: group(&pipelines[FIRST], i, &[0, 2, 3, 4]),
                relax_light: group(&pipelines[LIGHT], i, &[0, 2, 3, 4]),
                relax_dark: group(&pipelines[DARK], i, &[0, 2, 3, 4]),
                next: (i + 1 < plan.len()).then(|| {
                    [
                        group(&pipelines[GATHER], i, &[0, 1, 2, 3, 4]),
                        group(&pipelines[SPREAD], i, &[0, 1, 2]),
                        group(&pipelines[JOIN], i, &[0, 1, 4]),
                    ]
                }),
                groups: blocks(&plan[i].cells),
                next_groups: blocks(&plan[(i + 1).min(plan.len() - 1)].stored),
            })
            .collect();
        let finest = blocks(&plan[0].cells);
        let pass = |entry: &str, used: &[u32], size: [u32; 3]| {
            let pipeline = gpu.compute_pipeline(&source, entry);
            let group = group(&pipeline, 0, used);
            Pass {
                pipeline,
                group,
                size,
            }
        };
        let row = |len: u32| {
            let groups = len.div_ceil(64);
            [groups.min(65535), groups.div_ceil(65535), 1]
        };
        Self {
            sums: vec![
                pass("add_first", &[0, 8], row(parts[2])),
                pass("add_second", &[0, 8], row(parts[3])),
                pass("add_third", &[0, 8], [parts[4], 1, 1]),
            ],
            add_left: pass("add_left", &[0, 3, 4, 8], row(parts[1])),
            find_mean: pass("find_mean", &[0, 8, 9], [1; 3]),
            begin: pass("begin", &[0, 3, 4, 5, 9], finest),
            add_answer: pass("add_answer", &[0, 2, 3, 8], row(parts[1])),
            find_keep: pass("find_keep", &[0, 8, 9], [1; 3]),
            turn: pass("turn", &[0, 2, 6, 9], finest),
            try_way: pass("try_way", &[0, 4, 6, 7], finest),
            add_change: pass("add_change", &[0, 6, 7, 8], row(parts[1])),
            find_far: pass("find_far", &[0, 8, 9], [1; 3]),
            go: pass("go", &[0, 3, 5, 6, 7, 9], finest),
            task,
            faces,
            pressure,
            levels,
            pipelines,
        }
    }

    /// Record the faces of all coarser grids. Needed when the ones of the first grid have changed.
    pub fn join_faces(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.pipelines[JOIN]);
        for level in &self.levels {
            if let Some([_, _, join]) = &level.next {
                pass.set_bind_group(0, join, &[]);
                let [x, y, z] = level.next_groups;
                pass.dispatch_workgroups(x, y, z);
            }
        }
    }

    /// Record `rounds` rounds that improve the pressure. The faces and the task must be ready.
    pub fn solve(&self, pass: &mut wgpu::ComputePass<'_>, rounds: u32) {
        self.add_left.run(pass);
        self.add_up(pass);
        self.find_mean.run(pass);
        self.begin.run(pass);
        for _ in 0..rounds {
            self.cycle(pass);
            self.add_answer.run(pass);
            self.add_up(pass);
            self.find_keep.run(pass);
            self.turn.run(pass);
            self.try_way.run(pass);
            self.add_change.run(pass);
            self.add_up(pass);
            self.find_far.run(pass);
            self.go.run(pass);
        }
    }

    fn add_up(&self, pass: &mut wgpu::ComputePass<'_>) {
        for sum in &self.sums {
            sum.run(pass);
        }
    }

    /// Down to the coarsest grid and back.
    fn cycle(&self, pass: &mut wgpu::ComputePass<'_>) {
        let run = |pass: &mut wgpu::ComputePass<'_>,
                   pipeline: usize,
                   group: &wgpu::BindGroup,
                   size: [u32; 3]| {
            pass.set_pipeline(&self.pipelines[pipeline]);
            pass.set_bind_group(0, group, &[]);
            let [x, y, z] = size;
            pass.dispatch_workgroups(x, y, z);
        };
        for level in &self.levels {
            run(pass, FIRST, &level.first, level.groups);
            run(pass, DARK, &level.relax_dark, level.groups);
            if let Some([gather, ..]) = &level.next {
                run(pass, GATHER, gather, level.next_groups);
            } else {
                for _ in 0..LAST_ROUNDS {
                    run(pass, LIGHT, &level.relax_light, level.groups);
                    run(pass, DARK, &level.relax_dark, level.groups);
                }
            }
        }
        for level in self.levels.iter().rev() {
            if let Some([_, spread, _]) = &level.next {
                run(pass, SPREAD, spread, level.groups);
                run(pass, DARK, &level.relax_dark, level.groups);
            }
            run(pass, LIGHT, &level.relax_light, level.groups);
        }
    }
}
