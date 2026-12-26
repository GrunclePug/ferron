//! Whether surfaces lose light, send it both ways alike, and choose directions with the chances that they say.

use ferron_gpu::{GpuContext, Way, read_buffer};
use glam::Affine3A;

use super::*;
use crate::layout::{Kind, layout, module};
use crate::{Mesh, Stage, World};

const SHADER: &str = "
struct Settings { matter: u32, up: f32, turn: f32, tilt: f32 }
struct Sums { sampled: vec4<f32>, summed: vec4<f32>, shapes: vec4<f32>, ways: vec4<f32> }
@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read_write> out: array<Sums>;

fn direction(up: f32, turn: f32) -> vec3<f32> {
    let flat = sqrt(max(1.0 - up * up, 0.0));
    return vec3(flat * cos(turn), flat * sin(turn), up);
}

@compute @workgroup_size(64)
fn ask(@builtin(global_invocation_id) id: vec3<u32>) {
    var dice = vec4(id.xy, settings.matter, 7u);
    let matter = matters[settings.matter];
    var spot: Spot;
    spot.flat = vec3(0.0, 0.0, 1.0);
    spot.normal = direction(cos(settings.tilt), 0.7);
    spot.front = true;
    spot.solid = 1.0;
    spot.colour = matter.colour;
    spot.rough = matter.rough;
    spot.metal = matter.metal;
    spot.clear = matter.clear;
    spot.matter = settings.matter;
    let eye = direction(settings.up, settings.turn);
    let look = look_of(spot, eye);
    var sums: Sums;
    const TIMES = 256u;
    for (var i = 0u; i < TIMES; i++) {
        // What `scatter` finds.
        let way = scatter(look, roll(&dice));
        sums.sampled += way.light;
        sums.shapes.x += way.light.x * (0.2 + way.along.x * way.along.x);
        // All directions evenly.
        let even = roll(&dice);
        let along = direction(2.0 * even.x - 1.0, 2.0 * PI * even.y);
        let value = value_of(look, along);
        sums.summed += value.light * 4.0 * PI;
        sums.shapes.y += value.light.x * 4.0 * PI * (0.2 + along.x * along.x);
        sums.shapes.z += value.chance * 4.0 * PI;
        // The same way back.
        let there = direction(0.05 + 0.95 * even.z, 2.0 * PI * even.w);
        let on = value_of(look, there).light / there.z;
        let back = value_of(look_of(spot, there), eye).light / eye.z;
        sums.ways.x += dot(abs(on - back), Light(1.0));
        sums.ways.y += dot(on + back, Light(0.5));
    }
    sums.sampled /= f32(TIMES);
    sums.summed /= f32(TIMES);
    sums.shapes /= f32(TIMES);
    sums.ways /= f32(TIMES);
    out[id.y * 64u + id.x] = sums;
}
";

/// What a surface does with light of 1 from everywhere, seen from one direction.
#[derive(Clone, Copy, Debug)]
struct Answer {
    /// How much of it one sees, by the directions that `scatter` chooses, and over all directions.
    sampled: [f32; 4],
    summed: [f32; 4],
    /// The same for light with a shape.
    shapes: [f32; 2],
    /// The sum of all chances.
    chances: f32,
    /// How much the way there differs from the way back, on average.
    ways: f32,
}

impl Answer {
    /// Whether directions are chosen with the chances that they have.
    fn adds_up(&self, name: &str) {
        let same = |a: f32, b: f32| (a / b - 1.0).abs() < 0.03;
        assert!(same(self.sampled[0], self.summed[0]), "{name}: {self:?}");
        assert!(same(self.shapes[0], self.shapes[1]), "{name}: {self:?}");
        assert!(self.chances < 1.03, "{name}: {self:?}");
    }
}

/// Asks the shader about surfaces.
struct Bench {
    gpu: GpuContext,
    stage: Stage,
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    settings: wgpu::Buffer,
    out: wgpu::Buffer,
}

impl Bench {
    const ROWS: u32 = 64;

    fn new(matters: &[Matter]) -> Self {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let mut world = World::new();
        for matter in matters {
            world
                .add(Mesh::ball(1.0, 8), *matter, Affine3A::IDENTITY)
                .expect("a ball is fine");
        }
        let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
        let own = layout(&gpu, "matters", &[(0, Kind::Uniform), (1, Kind::Write)]);
        let shader = module(&gpu, "matters", stage.source() + SHADER);
        let pipeline = stage.pipeline(&gpu, &own, &shader, "ask");
        let settings = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("matters"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out = gpu.storage_buffer("matters", 64 * Self::ROWS * 16);
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("matters"),
            layout: &own,
            entries: &[(0, &settings), (1, &out)].map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }),
        });
        Self {
            gpu,
            stage,
            pipeline,
            group,
            settings,
            out,
        }
    }

    /// `up` is the cosine between the eye and the surface, `turn` its angle around, and `tilt` how far bumps turn the
    /// normal.
    fn ask(&self, matter: usize, up: f32, turn: f32, tilt: f32) -> Answer {
        let gpu = &self.gpu;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let settings = [matter as u32, up.to_bits(), turn.to_bits(), tilt.to_bits()];
        gpu.record_write(&mut encoder, &self.settings, &settings);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        self.stage.bind(&mut pass);
        pass.dispatch_workgroups(1, Self::ROWS, 1);
        drop(pass);
        gpu.queue.submit(Some(encoder.finish()));
        let count = (64 * Self::ROWS) as usize;
        let rows: Vec<[f32; 16]> = read_buffer(gpu, &self.out, count).expect("the device works");
        let mean =
            |i: usize| (rows.iter().map(|r| f64::from(r[i])).sum::<f64>() / count as f64) as f32;
        let four = |first: usize| std::array::from_fn(|i| mean(first + i));
        Answer {
            sampled: four(0),
            summed: four(4),
            shapes: [mean(8), mean(9)],
            chances: mean(10),
            ways: mean(12) / mean(13).max(1e-9),
        }
    }
}

fn mirror(rough: f32) -> Matter {
    Matter {
        colour: Bands::ALL,
        ..Matter::metal(Metal::Silver, rough)
    }
}

/// White surfaces give back all light, from wherever one looks, and almost as much from there. Rough ones aren't quite
/// alike in both directions, because what several facets send on (Turquin 2019) only knows of the eye.
#[test]
fn no_light_gets_lost_on_the_way() {
    let clay = Matter {
        grain: 1.0,
        ..Matter::matte(Bands::ALL)
    };
    let cases = [
        ("mirror", mirror(0.0), 0.001, 0.0),
        ("smooth metal", mirror(0.3), 0.01, 0.04),
        ("rough metal", mirror(0.7), 0.01, 0.16),
        ("paint", Matter::glossy(Bands::ALL, 0.4), 0.02, 0.01),
        ("clay", clay, 0.01, 1e-5),
    ];
    let bench = Bench::new(&cases.map(|(_, matter, ..)| matter));
    for (i, (name, _, within, ways)) in cases.into_iter().enumerate() {
        for up in [0.1, 0.4, 0.9] {
            let found = bench.ask(i, up, 0.4, 0.0);
            println!("{name}, {up}: {found:?}");
            assert!((found.sampled[0] - 1.0).abs() < within, "{name}, {up}");
            assert!(found.ways <= ways, "{name}, {up}: {}", found.ways);
            if i > 0 {
                found.adds_up(name);
            }
        }
    }
}

/// The same for metal whose bumps would send some light into the surface.
#[test]
fn bumps_have_no_dark_rims() {
    let matters = [mirror(0.0), mirror(0.3), mirror(0.6)];
    let bench = Bench::new(&matters);
    for (i, matter) in matters.iter().enumerate() {
        for tilt in [0.1_f32, 0.3, 0.6] {
            for (up, turn) in [(0.1, 0.7), (0.1, 3.84), (0.5, 3.84), (0.9, 2.0)] {
                let found = bench.ask(i, up, turn, tilt);
                let name = format!("{} rough, {tilt} tilted, {up} up", matter.rough);
                println!("{name}: {found:?}");
                assert!((found.sampled[0] - 1.0).abs() < 0.01, "{name}");
                if i > 0 {
                    found.adds_up(&name);
                }
            }
        }
    }
}
