//! Compares ways to turn the particles of a liquid into a surface. `make surface-bench` runs it.
//!
//! `--software` measures lavapipe instead of the graphics card, `--quick` leaves out the times, and
//! `--times` everything else.

mod contact;
mod measure;
mod methods;
mod scenes;

use std::thread;
use std::time::Instant;

use ferron_core::glam::Vec3;
use ferron_gpu::{GpuContext, read_buffer};

use measure::{Errors, Field, Look, tremble};
use methods::{Method, Methods, Nodes, Ready};
use scenes::{Mark, SPACING, Scene};

const SAMPLES: usize = 9;

/// Distances between nodes, in particle spacings.
const STEPS: [f32; 3] = [1.0, 0.7, 0.5];

const METHODS: [(&str, Method); 9] = [
    ("fullness", Method::Plain),
    ("mean place", Method::Mean),
    ("mean place, hollows fixed", Method::Fixed),
    ("mean place, 5 rounds", Method::Rounds(5)),
    ("mean place, 20 rounds", Method::Rounds(20)),
    ("fullness, 5 rounds", Method::PlainRounds(5)),
    ("anisotropic", Method::Stretched),
    ("counting", Method::Counted),
    ("**two widths**", Method::Chosen),
];

fn upload(gpu: &GpuContext, places: &[Vec3]) -> (wgpu::Buffer, u32) {
    let count = places.len() as u32;
    let buffer = gpu.storage_buffer("positions", 3 * count);
    gpu.queue
        .write_buffer(&buffer, 0, bytemuck::cast_slice(places));
    (buffer, count)
}

/// The surface of some particles on the graphics card, brought back.
fn surface(
    gpu: &GpuContext,
    all: &Methods,
    method: Method,
    nodes: Nodes,
    places: &[Vec3],
) -> Field {
    let (positions, count) = upload(gpu, places);
    let particles = (&positions, count);
    let ready = all.ready(gpu, method, nodes, particles, SPACING, [[None; 2]; 3]);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    ready.encode(gpu, &mut encoder);
    gpu.queue.submit(Some(encoder.finish()));
    let values = read_buffer(gpu, ready.values(), nodes.len() as usize).expect("read the surface");
    Field { nodes, values }
}

fn nodes_for(places: &[Vec3], step: f32) -> Nodes {
    // Not in line with anything in the scenes.
    let shift = Vec3::new(0.13, 0.37, 0.71);
    Nodes::around(places, step * SPACING, 5.0 * SPACING, shift)
}

/// What a method does with all scenes.
struct Report {
    errors: Vec<Errors>,
    /// Changes from picture to picture at rest and in even motion, in spacings and degrees.
    rest: [f32; 2],
    moving: [f32; 2],
}

fn examine(gpu: &GpuContext, all: &Methods, scenes: &[Scene], method: Method, step: f32) -> Report {
    let errors = scenes
        .iter()
        .map(|scene| {
            let places = &scene.pictures[0];
            surface(gpu, all, method, nodes_for(places, step), places).errors(scene)
        })
        .collect();

    let pool = &scenes[0];
    let nodes = nodes_for(&pool.pictures[0], step);
    let rest: Vec<Look> = pool
        .pictures
        .iter()
        .map(|places| surface(gpu, all, method, nodes, places).look(&pool.marks))
        .collect();

    // A wave that moves less than a node distance from picture to picture.
    let wave = &scenes[1];
    let moving: Vec<Look> = (0..9)
        .map(|picture| {
            let way = Vec3::new(0.23, 0.11, 0.17) * step * SPACING * picture as f32;
            let places: Vec<Vec3> = wave.pictures[0].iter().map(|p| *p + way).collect();
            let place = |mark: &Mark| Mark {
                place: mark.place + way,
                ..*mark
            };
            let marks: Vec<Mark> = wave.marks.iter().map(place).collect();
            let nodes = nodes_for(&wave.pictures[0], step);
            surface(gpu, all, method, nodes, &places).look(&marks)
        })
        .collect();
    Report {
        errors,
        rest: tremble(&rest),
        moving: tremble(&moving),
    }
}

/// Median milliseconds from submitting the work until it is done, for one of `repeats`.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn time(gpu: &GpuContext, repeats: u32, encode: impl Fn(&mut wgpu::CommandEncoder)) -> f64 {
    let mut samples: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            for _ in 0..repeats {
                encode(&mut encoder);
            }
            let commands = encoder.finish();
            let start = Instant::now();
            gpu.queue.submit(Some(commands));
            gpu.wait_idle().expect("the GPU finishes");
            start.elapsed().as_secs_f64() * 1000.0 / f64::from(repeats)
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    samples[SAMPLES / 2]
}

/// What a table says about one method and scene.
type Cell = fn(&Errors) -> String;

fn accuracy(gpu: &GpuContext, all: &Methods) {
    let scenes = scenes::known(gpu);
    let jobs: Vec<_> = METHODS
        .iter()
        .flat_map(|(name, method)| STEPS.map(|step| (*name, *method, step)))
        .collect();
    let mut reports = Vec::with_capacity(jobs.len());
    for jobs in jobs.chunks(9) {
        thread::scope(|scope| {
            let threads: Vec<_> = jobs
                .iter()
                .map(|(_, method, step)| {
                    let scenes = &scenes;
                    scope.spawn(move || examine(gpu, all, scenes, *method, *step))
                })
                .collect();
            for thread in threads {
                reports.push(thread.join().expect("nothing goes wrong"));
            }
        });
    }

    let names: Vec<&str> = scenes.iter().map(|scene| scene.name).collect();
    let tables: [(&str, Cell); 3] = [
        ("Error of the normals in degrees", |errors| {
            let lost = 100.0 * errors.lost;
            match lost {
                50.0.. => "lost".into(),
                1.0.. => format!("{:.2}, {lost:.0}% lost", errors.tilt),
                _ => format!("{:.2}", errors.tilt),
            }
        }),
        (
            "Error of the height in spacings: on average, and around that",
            |errors| {
                if errors.lost > 0.5 {
                    "lost".into()
                } else {
                    format!("{:+.2}, {:.3}", errors.high, errors.rough)
                }
            },
        ),
        ("Error of the volume in percent", |errors| {
            format!("{:+.1}", 100.0 * errors.volume)
        }),
    ];
    for (title, value) in tables {
        println!("\n{title}:\n");
        println!("| Method | Nodes | {} |", names.join(" | "));
        println!("| --- | --- |{}", " --- |".repeat(names.len()));
        for ((name, _, step), report) in jobs.iter().zip(&reports) {
            let cells: Vec<String> = report.errors.iter().map(value).collect();
            println!("| {name} | {step} | {} |", cells.join(" | "));
        }
    }
    println!("\nChange from one picture to the next, in spacings and degrees:\n");
    println!(
        "| Method | Nodes | Height at rest | Normal at rest | Height moving | Normal moving |"
    );
    println!("| --- | --- | --- | --- | --- | --- |");
    for ((name, _, step), Report { rest, moving, .. }) in jobs.iter().zip(&reports) {
        println!(
            "| {name} | {step} | {:.4} | {:.2} | {:.4} | {:.2} |",
            rest[0], rest[1], moving[0], moving[1]
        );
    }
}

fn contacts(gpu: &GpuContext) {
    println!("\n**Two widths**, for matter at rest in a tank:\n");
    println!(
        "| Matter | Nodes | Gaps on walls and solids | Hidden air | Climbs walls by | Rough | \
         Rough along walls |"
    );
    println!("| --- | --- | --- | --- | --- | --- | --- |");
    for filled in scenes::filled(gpu) {
        for step in STEPS {
            let found = contact::contact(gpu, &filled, step);
            println!(
                "| {} | {step} | {} of {} | {} nodes | {:+.3} | {:.3} | {:.3} |",
                filled.name,
                found.gaps,
                found.wet,
                found.hidden,
                found.climbs,
                found.rough[0],
                found.rough[1],
            );
        }
    }
}

/// Keeps the graphics card busy until it runs at its full clock.
fn warm_up(gpu: &GpuContext, ready: &Ready<'_>) {
    for _ in 0..40 {
        time(gpu, 10, |encoder| ready.encode(gpu, encoder));
    }
}

fn speed(gpu: &GpuContext, all: &Methods, software: bool) {
    let counts: &[u32] = if software {
        &[60_000]
    } else {
        &[60_000, 1_000_000]
    };
    let warm = std::cell::Cell::new(false);
    let fields: Vec<_> = counts
        .iter()
        .map(|count| {
            let (spacing, places) = scenes::splash(gpu, *count, 0.35);
            (upload(gpu, &places), spacing)
        })
        .collect();
    println!("\nMilliseconds for a splash:\n");
    let titles: Vec<String> = fields
        .iter()
        .map(|((_, count), _)| format!("{count} particles"))
        .collect();
    println!("| Method | Nodes | {} |", titles.join(" | "));
    println!("| --- | --- |{}", " --- |".repeat(titles.len()));
    let painted = (
        "**two widths**, with colours and velocities",
        Method::Painted,
    );
    for (name, method) in METHODS.into_iter().chain([painted]) {
        for step in STEPS {
            let cells: Vec<String> = fields
                .iter()
                .map(|((positions, count), spacing)| {
                    let step = step * spacing;
                    let side = (1.0 / step).ceil() as u32 + 7;
                    if side > 256 {
                        return "too many nodes".into();
                    }
                    let nodes = Nodes {
                        lower: Vec3::splat(-3.0 * step),
                        step,
                        counts: [side; 3],
                    };
                    let walls = [[Some(0.0), Some(1.0)]; 3];
                    let ready = all.ready(gpu, method, nodes, (positions, *count), *spacing, walls);
                    if !software && !warm.replace(true) {
                        warm_up(gpu, &ready);
                    }
                    let once = time(gpu, 1, |encoder| ready.encode(gpu, encoder));
                    if once > 5.0 {
                        return format!("{once:.2}");
                    }
                    let repeats = (5.0 / once).min(20.0) as u32;
                    format!(
                        "{:.2}",
                        time(gpu, repeats, |encoder| ready.encode(gpu, encoder))
                    )
                })
                .collect();
            println!("| {name} | {step} | {} |", cells.join(" | "));
        }
    }
}

fn main() {
    let has = |name: &str| std::env::args().any(|argument| argument == name);
    let software = has("--software");
    let gpu = GpuContext::new_headless(software).expect("a Vulkan device");
    println!(
        "Adapter: {}, driver {} {}",
        gpu.adapter_info.name, gpu.adapter_info.driver, gpu.adapter_info.driver_info
    );
    let all = Methods::new(&gpu);
    if !has("--times") {
        accuracy(&gpu, &all);
        contacts(&gpu);
    }
    if !has("--quick") {
        speed(&gpu, &all, software);
    }
}
