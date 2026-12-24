//! How long different ways of adding particles to a grid take, and of reading it again.
//! `make materials-transfer-bench` runs it. `--software` measures lavapipe instead of the
//! graphics card.

use bytemuck::{Pod, Zeroable};
use ferron_core::{D2, D3, Dim, Rng};
use ferron_gpu::{GpuContext, GpuTimers, prelude, read_buffer};
use wgpu::util::DeviceExt as _;

const SAMPLES: usize = 15;

/// `Box` in the shader.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Space {
    blocks: [u32; 4],
    cell: f32,
    scale: f32,
    count: u32,
    pad: u32,
}

const _: () = assert!(size_of::<Space>() == 32);

/// A block of matter in the middle of a box, sorted by cell.
struct Scene {
    space: Space,
    particles: Vec<[f32; 4]>,
    starts: Vec<u32>,
    /// Blocks of the grid with particles.
    full: Vec<u32>,
    /// Those and the ones that their particles reach.
    touched: Vec<u32>,
    /// Where each block is in `full`.
    slots: Vec<u32>,
}

impl Scene {
    /// `each` particles in every cell on average, at random places.
    fn new<D: Dim>(count: u32, each: u32) -> Self {
        let mut rng = Rng::new(1, 0);
        let side = if D::AXES == 2 { 8_u32 } else { 4 };
        let filled = f64::from(count / each);
        let across = libm::pow(filled, 1.0 / D::AXES as f64);
        let blocks = (across / f64::from(side)) as u32 + 4;
        let cell = 0.01;
        let nodes = (blocks * side).pow(D::AXES as u32);
        let mut keyed: Vec<(u32, [[f32; 4]; 5])> = (0..count)
            .map(|_| {
                let mut record = [[0.0; 4]; 5];
                let mut base = [0_u32; 3];
                for (axis, base) in base.iter_mut().enumerate().take(D::AXES) {
                    let x = f64::from(side) + f64::from(rng.next_f32()) * across;
                    record[0][axis] = x as f32 * cell;
                    *base = (record[0][axis] / cell - 0.5) as u32;
                    record[1][axis] = rng.next_f32() - 0.5;
                    for change in &mut record[2 + axis][..D::AXES] {
                        *change = (rng.next_f32() - 0.5) / cell;
                    }
                }
                record[0][3] = 1.0;
                let index = |of: &dyn Fn(u32) -> u32, side: u32| {
                    base[..D::AXES]
                        .iter()
                        .rev()
                        .fold(0, |sum, b| sum * side + of(*b))
                };
                let key = index(&|b| b / side, blocks) * 64 + index(&|b| b % side, side);
                (key, record)
            })
            .collect();
        keyed.sort_by_key(|(key, _)| *key);
        let mut starts = vec![0; nodes as usize + 1];
        for (key, _) in &keyed {
            starts[*key as usize + 1] += 1;
        }
        for i in 1..starts.len() {
            starts[i] += starts[i - 1];
        }
        let mut slots = vec![u32::MAX; nodes as usize / 64];
        let mut touched = slots.clone();
        let mut full = vec![];
        for block in 0..nodes / 64 {
            if starts[block as usize * 64] == starts[block as usize * 64 + 64] {
                continue;
            }
            slots[block as usize] = full.len() as u32;
            full.push(block);
            for corner in 0..1_u32 << D::AXES {
                let steps = (0..D::AXES as u32).map(|axis| (corner >> axis & 1) * blocks.pow(axis));
                touched[(block + steps.sum::<u32>()) as usize] = 1;
            }
        }
        let touched = (0..nodes / 64)
            .filter(|b| touched[*b as usize] == 1)
            .collect();
        Self {
            space: Space {
                blocks: [blocks; 4],
                cell,
                scale: 65_536.0,
                count,
                pad: 0,
            },
            particles: keyed
                .iter()
                .flat_map(|(_, record)| record[..2 + D::AXES].to_vec())
                .collect(),
            starts,
            full,
            touched,
            slots,
        }
    }
}

/// How many workgroups a shader needs.
#[derive(Clone, Copy)]
enum Groups {
    Particles,
    Full,
    Touched,
}

/// The shaders of one way, with the bindings they use.
type Shaders<'a> = &'a [(&'a str, &'a [u32], Groups)];

fn measure<D: Dim>(gpu: &GpuContext, count: u32, each: u32) {
    let scene = Scene::new::<D>(count, each);
    let timers = GpuTimers::new(gpu).expect("the device has timestamps");
    let bits = if D::AXES == 2 { 3 } else { 2 };
    let source = format!(
        "{}const BITS: u32 = {bits}u;\n{}",
        prelude::<D>(),
        include_str!("transfers.wgsl")
    );
    let filled = |contents: &[u8], usage| {
        gpu.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
    };
    let storage = wgpu::BufferUsages::STORAGE;
    let nodes = scene.starts.len() as u32 - 1;
    let stencil = 3_u32.pow(D::AXES as u32);
    let buffers = [
        filled(
            bytemuck::bytes_of(&scene.space),
            wgpu::BufferUsages::UNIFORM,
        ),
        filled(bytemuck::cast_slice(&scene.particles), storage),
        filled(bytemuck::cast_slice(&scene.starts), storage),
        filled(bytemuck::cast_slice(&scene.full), storage),
        gpu.storage_buffer("parts", scene.full.len() as u32 * 64 * stencil * 4),
        filled(bytemuck::cast_slice(&scene.slots), storage),
        gpu.storage_buffer("nodes", nodes * 4),
        gpu.storage_buffer("counters", nodes * 4),
        gpu.storage_buffer("results", count * (D::AXES as u32 + 1) * 4),
        filled(bytemuck::cast_slice(&scene.touched), storage),
    ];
    // Binding 3 is one of two lists.
    let bind = |pipeline: &wgpu::ComputePipeline, used: &[u32], groups: Groups| {
        let entries: Vec<_> = used
            .iter()
            .map(|i| match (i, groups) {
                (3, Groups::Touched) => (3, &buffers[9]),
                _ => (*i, &buffers[*i as usize]),
            })
            .collect();
        gpu.bind_group(pipeline, &entries)
    };
    use Groups::{Full, Particles, Touched};
    let ways: [(&str, Shaders); 8] = [
        (
            "atomics on the grid",
            &[
                ("atomics", &[0, 1, 7], Particles),
                ("atomics_end", &[0, 3, 6, 7], Touched),
            ],
        ),
        (
            "each node searches",
            &[("gather", &[0, 1, 2, 3, 6], Touched)],
        ),
        (
            "sums for each cell",
            &[
                ("cells", &[0, 1, 2, 3, 4], Full),
                ("cells_end", &[0, 3, 4, 5, 6], Touched),
            ],
        ),
        (
            "atomics in each block",
            &[
                ("shared_atomics", &[0, 1, 2, 3, 4], Full),
                ("blocks_end", &[0, 3, 4, 5, 6], Touched),
            ],
        ),
        (
            "turns after each particle",
            &[
                ("turns", &[0, 1, 2, 3, 4], Full),
                ("blocks_end", &[0, 3, 4, 5, 6], Touched),
            ],
        ),
        (
            "turns after each cell",
            &[
                ("blocks", &[0, 1, 2, 3, 4], Full),
                ("blocks_end", &[0, 3, 4, 5, 6], Touched),
            ],
        ),
        (
            "reading: each particle",
            &[("read_nodes", &[0, 1, 6, 8], Particles)],
        ),
        (
            "reading: shared nodes",
            &[("read_shared", &[0, 1, 2, 3, 6, 8], Full)],
        ),
    ];
    let mut first: Option<Vec<f32>> = None;
    for (name, stages) in ways {
        let stages: Vec<_> = stages
            .iter()
            .map(|(entry, used, groups)| {
                let pipeline = gpu.compute_pipeline(&source, entry);
                let group = bind(&pipeline, used, *groups);
                let groups = match groups {
                    Particles => count.div_ceil(64),
                    Full => scene.full.len() as u32,
                    Touched => scene.touched.len() as u32,
                };
                (pipeline, group, groups)
            })
            .collect();
        let mut times: Vec<f64> = (0..SAMPLES)
            .map(|_| {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: Some(timers.compute_writes(0)),
                });
                for (pipeline, group, groups) in &stages {
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, group, &[]);
                    pass.dispatch_workgroups(*groups, 1, 1);
                }
                drop(pass);
                timers.resolve(&mut encoder, 2);
                gpu.queue.submit(Some(encoder.finish()));
                timers.read_pass_ms(gpu, 1).expect("read the time")[0]
            })
            .collect();
        times.sort_by(f64::total_cmp);
        // Whether they agree.
        let mut off = String::new();
        if !name.starts_with("reading") {
            let sums: Vec<f32> =
                read_buffer(gpu, &buffers[6], nodes as usize * 4).expect("read the grid");
            let first = first.get_or_insert_with(|| sums.clone());
            let worst = first.iter().zip(&sums).map(|(a, b)| (a - b).abs());
            off = format!("{:.1e}", worst.fold(0.0, f32::max));
        }
        println!(
            "| {}D | {count} | {each} | {name} | {:.3} | {off} |",
            D::AXES,
            times[SAMPLES / 2]
        );
    }
}

fn main() {
    let software = std::env::args().any(|argument| argument == "--software");
    let gpu = GpuContext::new_headless(software).expect("a Vulkan device");
    println!(
        "Adapter: {}, driver {} {}",
        gpu.adapter_info.name, gpu.adapter_info.driver, gpu.adapter_info.driver_info
    );
    println!("|  | Particles | In each cell | How | Time (ms) | Off by |");
    println!("| --- | --- | --- | --- | --- | --- |");
    let counts: &[u32] = if software {
        &[20_000]
    } else {
        &[100_000, 1_000_000]
    };
    for count in counts {
        measure::<D2>(&gpu, *count, 4);
        measure::<D3>(&gpu, *count, 8);
        measure::<D3>(&gpu, *count, 32);
    }
}
