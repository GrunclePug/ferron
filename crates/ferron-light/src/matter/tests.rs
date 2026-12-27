//! Whether surfaces lose light, send it both ways alike, and choose directions with the chances that they say.

use ferron_gpu::{GpuContext, Way, read_buffer};
use glam::Affine3A;

use super::*;
use crate::layout::{Kind, layout, module};
use crate::{Mesh, Stage, World};

const SHADER: &str = "
struct Settings { matter: u32, up: f32, turn: f32, tilt: f32 }
struct Sums { sampled: vec4<f32>, summed: vec4<f32>, shapes: vec4<f32>, ways: vec4<f32> }
@group(2) @binding(0) var<uniform> settings: Settings;
@group(2) @binding(1) var<storage, read_write> out: array<Sums>;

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
    spot.even = spot.flat;
    if settings.tilt < 0.0 {
        spot.normal = facing_back(spot.normal, -direction(settings.up, settings.turn));
        spot.even = spot.normal;
    }
    spot.brushed = matter.brushed;
    spot.brush = vec3(cos(matter.brush_turn), sin(matter.brush_turn), 0.0);
    spot.film = matter.film;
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

// What a facet reflects, for each hundredth of the cosine.
@compute @workgroup_size(64)
fn film(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.y > 0u {
        return;
    }
    let matter = matters[settings.matter];
    var look: Look;
    look.straight = mix(Light(square((matter.bend - 1.0) / (matter.bend + 1.0))), matter.colour, matter.metal);
    look.film = matter.film;
    look.film_bend = matter.film_bend;
    let cosine = (f32(id.x) + 0.5) / 64.0;
    out[id.x].sampled = facet(look, cosine);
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
    films: wgpu::ComputePipeline,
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
        let pipeline = stage.layouts().pipeline(&gpu, &own, &shader, "ask");
        let films = stage.layouts().pipeline(&gpu, &own, &shader, "film");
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
            films,
            group,
            settings,
            out,
        }
    }

    fn run(&self, pipeline: &wgpu::ComputePipeline, settings: [u32; 4]) -> Vec<[f32; 16]> {
        let gpu = &self.gpu;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.record_write(&mut encoder, &self.settings, &settings);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(2, &self.group, &[]);
        self.stage.bind(&mut pass);
        pass.dispatch_workgroups(1, Self::ROWS, 1);
        drop(pass);
        gpu.queue.submit(Some(encoder.finish()));
        read_buffer(gpu, &self.out, (64 * Self::ROWS) as usize).expect("the device works")
    }

    /// `up` is the cosine between the eye and the surface, `turn` its angle around, and `tilt` how far bumps turn the
    /// normal. Below 0, a round shape turns it.
    fn ask(&self, matter: usize, up: f32, turn: f32, tilt: f32) -> Answer {
        let settings = [matter as u32, up.to_bits(), turn.to_bits(), tilt.to_bits()];
        let rows = self.run(&self.pipeline, settings);
        let mean = |i: usize| {
            (rows.iter().map(|r| f64::from(r[i])).sum::<f64>() / rows.len() as f64) as f32
        };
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

/// A white surface, how much light it may lose or add, and how much the way there may differ from the way back.
type Case = (&'static str, Matter, f32, f32);

fn give_back_all(cases: &[Case]) {
    let bench = Bench::new(&cases.iter().map(|case| case.1).collect::<Vec<_>>());
    let mut wrong = vec![];
    for (i, (name, matter, within, ways)) in cases.iter().enumerate() {
        for up in [0.1, 0.4, 0.9] {
            let found = bench.ask(i, up, 0.4, 0.0);
            println!("{name}, {up}: {found:?}");
            if (found.sampled[0] - 1.0).abs() >= *within || found.ways > *ways {
                wrong.push(format!("{name}, {up}: {found:?}"));
            }
            // Even directions miss what is very smooth.
            if matter.rough > 0.1 && (matter.varnish == 0.0 || matter.varnish_rough > 0.1) {
                found.adds_up(name);
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// White surfaces give back all light, from wherever one looks, and almost as much from there. Rough ones aren't quite
/// alike in both directions, because what several facets send on (Turquin 2019) only knows of the eye.
#[test]
fn no_light_gets_lost_on_the_way() {
    let brushed = |rough, brushed| Matter {
        brushed,
        brush_turn: 0.9,
        ..mirror(rough)
    };
    let clay = Matter {
        grain: 1.0,
        ..Matter::matte(Bands::ALL)
    };
    give_back_all(&[
        ("mirror", mirror(0.0), 0.001, 0.0),
        ("smooth metal", mirror(0.3), 0.01, 0.04),
        ("rough metal", mirror(0.7), 0.01, 0.16),
        ("paint", Matter::glossy(Bands::ALL, 0.4), 0.02, 0.01),
        ("clay", clay, 0.01, 1e-5),
        ("brushed metal", brushed(0.3, 0.6), 0.01, 0.07),
        ("much brushed metal", brushed(0.2, 1.0), 0.01, 0.3),
        ("rough brushed metal", brushed(0.6, 0.8), 0.01, 0.25),
    ]);
}

/// The same for surfaces with varnish or velvet on them.
#[test]
fn layers_lose_little_light() {
    let varnished = |matter, varnish, varnish_rough| Matter {
        varnish,
        varnish_rough,
        ..matter
    };
    let velvet = |matter, fuzz_rough| Matter {
        fuzz: Bands::ALL,
        fuzz_rough,
        ..matter
    };
    let brushed = Matter {
        brushed: 0.5,
        ..mirror(0.4)
    };
    let plaster = Matter::matte(Bands::ALL);
    let paint = Matter::glossy(Bands::ALL, 0.4);
    let film = Matter {
        film: Some(Film {
            thick: 400.0,
            bend: 1.7,
        }),
        ..paint
    };
    give_back_all(&[
        (
            "varnished plaster",
            varnished(plaster, 1.0, 0.05),
            0.01,
            0.01,
        ),
        ("varnished paint", varnished(paint, 0.5, 0.3), 0.01, 0.01),
        (
            "varnished mirror",
            varnished(mirror(0.0), 1.0, 0.05),
            0.03,
            0.01,
        ),
        (
            "varnished metal",
            varnished(mirror(0.5), 1.0, 0.2),
            0.05,
            0.05,
        ),
        ("velvet", velvet(plaster, 0.5), 0.01, 1e-4),
        ("thin velvet", velvet(plaster, 0.2), 0.01, 1e-4),
        ("dust on paint", velvet(paint, 1.0), 0.02, 0.02),
        ("dust on metal", velvet(mirror(0.3), 1.0), 0.03, 0.05),
        (
            "all of it",
            velvet(varnished(brushed, 0.7, 0.3), 0.6),
            0.05,
            0.1,
        ),
        ("a film on paint", film, 0.02, 0.1),
    ]);
}

/// What a film reflects at one wavelength: light in it goes back and forth (Airy). The matter below bends light by
/// `n + ik`.
fn film_reflects(film: Film, below: [f64; 2], cosine: f64, nanometres: f64) -> f64 {
    let bend = f64::from(film.bend);
    let flat2 = 1.0 - cosine * cosine;
    let inside = libm::sqrt(1.0 - flat2 / (bend * bend));
    // The root of a complex number: what is left of the wave across the surface below.
    let [n, k] = below;
    let (re, im) = (n * n - k * k - flat2, 2.0 * n * k);
    let long = libm::hypot(re, im);
    let across = [libm::sqrt((long + re) / 2.0), libm::sqrt((long - re) / 2.0)];
    let divide = |[a, b]: [f64; 2], [c, d]: [f64; 2]| {
        let all = c * c + d * d;
        [(a * c + b * d) / all, (b * c - a * d) / all]
    };
    let times = |[a, b]: [f64; 2], [c, d]: [f64; 2]| [a * c - b * d, a * d + b * c];
    let turn = std::f64::consts::TAU * 2.0 * bend * f64::from(film.thick) * inside / nanometres;
    let late = [libm::cos(turn), libm::sin(turn)];
    let sum = |front: f64, back: [f64; 2]| {
        let more = times(back, late);
        let whole = divide(
            [front + more[0], more[1]],
            [1.0 + front * more[0], front * more[1]],
        );
        whole[0] * whole[0] + whole[1] * whole[1]
    };
    let front_s = (cosine - bend * inside) / (cosine + bend * inside);
    let front_p = (bend * cosine - inside) / (bend * cosine + inside);
    let up = bend * inside;
    let back_s = divide([up - across[0], -across[1]], [up + across[0], across[1]]);
    let square = [n * n - k * k, 2.0 * n * k];
    let (a, b) = (square.map(|v| v * inside), across.map(|v| v * bend));
    let back_p = divide([a[0] - b[0], a[1] - b[1]], [a[0] + b[0], a[1] + b[1]]);
    (sum(front_s, back_s) + sum(front_p, back_p)) / 2.0
}

/// Thin films have the colours that all wavelengths together give.
#[test]
fn films_have_the_colours_of_the_whole_spectrum() {
    let film = |thick, bend| Film { thick, bend };
    let on = |bend, film| Matter {
        bend,
        film: Some(film),
        ..Matter::glossy(Bands::NONE, 0.0)
    };
    let mut cases = vec![];
    for thick in [100.0, 250.0, 420.0, 700.0, 1100.0, 1900.0] {
        cases.push(("soap", 1.0, film(thick, 1.33)));
        cases.push(("oil on water", 1.33, film(thick, 1.5)));
        cases.push(("a coat on glass", 1.6, film(thick, 2.2)));
    }
    let bench = Bench::new(
        &cases
            .iter()
            .map(|(_, bend, film)| on(*bend, *film))
            .collect::<Vec<_>>(),
    );
    for (i, (name, bend, film)) in cases.iter().enumerate() {
        let rows = bench.run(&bench.films, [i as u32, 0, 0, 0]);
        let (mut worst, mut sum) = (0.0_f32, 0.0);
        for (x, row) in rows.iter().take(64).enumerate() {
            let cosine = (x as f64 + 0.5) / 64.0;
            let want =
                Bands::of_surface(|at| film_reflects(*film, [f64::from(*bend), 0.0], cosine, at));
            for (a, b) in row.iter().zip(want.0) {
                worst = worst.max((a - b).abs());
                sum += (a - b).abs() / 256.0;
            }
        }
        println!(
            "{name}, {} nm: off by {sum:.4}, at most {worst:.4}, {:?}",
            film.thick,
            &rows[63][..4]
        );
        // Only soap at a grazing angle is further off than 0.002.
        assert!(
            sum < 0.002 && worst < 0.06,
            "{name}, {} nm: {sum}, {worst}",
            film.thick
        );
    }
}

/// Bumps on white metal don't send light into the surface, where it would get lost.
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

/// The normals of a round shape aren't bumps, and light that would go into its triangles at the outline isn't lost.
#[test]
fn round_shapes_have_no_rims() {
    let matters = [mirror(0.0), mirror(0.5), mirror(0.7)];
    let bench = Bench::new(&matters);
    for (i, matter) in matters.iter().enumerate() {
        for tilt in [0.1_f32, 0.3] {
            for (up, turn) in [(0.1, 0.7), (0.1, 3.84), (0.5, 3.84), (0.9, 2.0)] {
                let found = bench.ask(i, up, turn, -tilt);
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
