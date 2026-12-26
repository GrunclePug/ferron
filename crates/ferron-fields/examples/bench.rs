//! How long steps take for each field, and how the better methods compare with the simple ones
//! when they are as exact. `make fields-bench` runs it. `--software` measures lavapipe instead of
//! the graphics card.

use std::f64::consts::TAU;
use std::time::Instant;

use ferron_core::glam::{Vec2, Vec3};
use ferron_fields::{
    Atoms, Cage, Change, D2, D3, Deep, DeepSettings, Dim, Edge, Floor, Flow, Grain, Heat,
    HeatSettings, Late, Map, Matter, Maxwell, MaxwellSettings, Medium, Paraxial, ParaxialSettings,
    Pole, Rich, Shallow, ShallowSettings, Shape, Sound, SoundSettings, Stencil, Stepping,
    Substance,
};
use ferron_gpu::{GpuContext, read_buffer};

const SAMPLES: usize = 7;
const STEPS: u32 = 20;
const WIDE: Stencil = Stencil::Wide { shortest: 4.0 };

/// Milliseconds from submitting some work until it is done.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn milliseconds(gpu: &GpuContext, record: impl FnOnce(&mut wgpu::CommandEncoder)) -> f64 {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    record(&mut encoder);
    let commands = encoder.finish();
    let start = Instant::now();
    gpu.queue.submit(Some(commands));
    gpu.wait_idle().expect("the GPU finishes");
    start.elapsed().as_secs_f64() * 1000.0
}

/// Median milliseconds for one step, and a line in the table.
fn steps(
    gpu: &GpuContext,
    name: &str,
    size: &[u32],
    mut record: impl FnMut(&mut wgpu::CommandEncoder, u32),
) {
    // The card needs a moment to reach its speed.
    let mut samples: Vec<f64> = (0..2 * SAMPLES)
        .map(|_| milliseconds(gpu, |encoder| record(encoder, STEPS)) / f64::from(STEPS))
        .skip(SAMPLES)
        .collect();
    samples.sort_by(f64::total_cmp);
    let taken = samples[SAMPLES / 2];
    let cells: f64 = size.iter().map(|&n| f64::from(n)).product();
    let sizes: Vec<String> = size.iter().map(u32::to_string).collect();
    println!(
        "| {name} | {} | {taken:.3} | {:.1} |",
        sizes.join(" × "),
        cells / taken / 1e6
    );
}

fn read(gpu: &GpuContext, buffer: &wgpu::Buffer, len: usize) -> Vec<f64> {
    let values: Vec<f32> = read_buffer(gpu, buffer, len).expect("read the values");
    values.into_iter().map(f64::from).collect()
}

fn closed<D: Dim>(stencil: Stencil, spacing: f32) -> SoundSettings<D> {
    let mut settings = SoundSettings::air(spacing);
    settings.stencil = stencil;
    settings.edges = D::per_axis(|_| [Edge::Wrap; 2]);
    settings.time_step = 0.8 * settings.longest_time_step(spacing);
    settings
}

fn waves<D: Dim>(gpu: &GpuContext, cells: u32) {
    let size = D::per_axis(|_| cells);
    let sizes = vec![cells; D::AXES];
    let map = || Map::<D>::new(size, 0.1);
    for (name, stencil) in [("simple", Stencil::Simple), ("wide", WIDE)] {
        let mut sound = Sound::new(gpu, closed(stencil, 0.1), map()).expect("good settings");
        let name = format!("Sound, {name}");
        steps(gpu, &name, &sizes, |encoder, steps| {
            sound.encode(gpu, encoder, steps)
        });
    }
    let mut sound = Sound::new(gpu, SoundSettings::air(0.1), map()).expect("good settings");
    steps(gpu, "Sound, wide, open edges", &sizes, |encoder, steps| {
        sound.encode(gpu, encoder, steps);
    });
    for (name, stencil, open) in [
        ("simple", Stencil::Simple, false),
        ("wide", WIDE, false),
        ("wide, open edges", WIDE, true),
    ] {
        let mut settings = MaxwellSettings::new(vec![Matter::empty()], 0.1);
        settings.stencil = stencil;
        if !open {
            settings.edges = D::per_axis(|_| [Edge::Wrap; 2]);
        }
        settings.time_step = 0.8 * settings.longest_time_step(0.1);
        let mut light = Maxwell::new(gpu, settings, map()).expect("good settings");
        steps(gpu, &format!("Light, {name}"), &sizes, |encoder, steps| {
            light.encode(gpu, encoder, steps);
        });
    }
}

/// Light in matter that fills everything and does more than slow it down.
fn rich<D: Dim>(gpu: &GpuContext, cells: u32) {
    let glass = Rich::glass(1.5);
    let atoms = |density| Rich {
        atoms: Some(Atoms {
            frequency: 1.0,
            width: 0.2,
            strength: 0.01,
            energy: 1.0,
            density,
            pump: 0.01,
            stays: [0.1, 100.0, 0.1],
            two: false,
            seed: 1,
        }),
        ..glass.clone()
    };
    let slanted = Grain::Along {
        first: Vec3::new(1.0, 0.5, 0.0),
        third: Vec3::Z,
    };
    let index = |permeable: f64| Rich::tensor(slanted, [2.0, 3.0, 4.0], [permeable, 1.0, 1.0], 1.0);
    let kinds: [(&str, Matter); 9] = [
        ("glass", Matter::glass(1.5)),
        (
            "glass with a pole",
            Matter::Clear {
                permittivity: 2.0,
                conductivity: 0.0,
                poles: vec![Pole::Lorentz {
                    strength: 0.2,
                    frequency: 3.0,
                    friction: 0.0,
                }],
            },
        ),
        (
            "an index that grows",
            Rich {
                kerr: 0.01,
                ..glass.clone()
            }
            .into(),
        ),
        (
            "an index that grows late",
            Rich {
                late: Some(Late {
                    strength: 0.01,
                    frequency: 0.1,
                    friction: 0.1,
                }),
                ..glass.clone()
            }
            .into(),
        ),
        (
            "an index that changes",
            Rich {
                changes: vec![Change::jump(0.5, 1.0, 1.0)],
                ..glass.clone()
            }
            .into(),
        ),
        ("atoms", atoms(f32::INFINITY).into()),
        ("atoms that glow", atoms(1e6).into()),
        ("slanted crystal", index(1.0).into()),
        ("slanted in both fields", index(2.0).into()),
    ];
    let settings = |matter| MaxwellSettings::<D> {
        edges: D::per_axis(|_| [Edge::Wrap; 2]),
        ..MaxwellSettings::new(vec![matter], 0.05)
    };
    let sizes = vec![cells; D::AXES];
    let map = || Map::<D>::new(D::per_axis(|_| cells), 0.05);
    for (name, matter) in kinds {
        let mut light = Maxwell::new(gpu, settings(matter), map()).expect("good settings");
        steps(gpu, &format!("Light, {name}"), &sizes, |encoder, steps| {
            light.encode(gpu, encoder, steps);
        });
    }
    let mut light = Maxwell::new(gpu, settings(Matter::empty()), map()).expect("good settings");
    let wide = cells as f32 * 0.05;
    let cage = Cage {
        lower: D::vec(|_| 0.45 * wide),
        upper: D::vec(|_| 0.55 * wide),
    };
    light.set_cages(gpu, &[cage], 20);
    let name = "Light, nothing, with a box that measures forces";
    steps(gpu, name, &sizes, |encoder, steps| {
        light.encode(gpu, encoder, steps);
    });
}

/// Whole beams, in steps along their way.
fn beams(gpu: &GpuContext, cells: u32) {
    let settings = ParaxialSettings {
        bend: -0.1,
        ..ParaxialSettings::new([cells; 2], 1.0, 1.0)
    };
    let mut light = Paraxial::new(gpu, settings).expect("good settings");
    steps(gpu, "Beam", &[cells; 2], |encoder, steps| {
        light.encode(gpu, encoder, steps);
    });
}

fn heat<D: Dim>(gpu: &GpuContext, cells: u32) {
    let map = Map::<D>::new(D::per_axis(|_| cells), 0.1);
    let mut settings = HeatSettings::new(vec![Substance::STEEL], 1.0);
    settings.stepping = Stepping::Simple;
    settings.time_step = (0.9 * settings.longest_simple_step(&map)) as f32;
    let mut heat = Heat::new(gpu, settings, map).expect("good settings");
    let sizes = vec![cells; D::AXES];
    steps(gpu, "Heat, one stage", &sizes, |encoder, steps| {
        heat.encode(gpu, encoder, steps);
    });
}

fn water(gpu: &GpuContext, cells: u32) {
    let floor = Floor::sea([cells; 2], 1.0, |_| -1.0);
    for (name, flow) in [("simple", Flow::Simple), ("sharp", Flow::Sharp)] {
        let mut settings = ShallowSettings::new(&floor, 1.0);
        settings.flow = flow;
        let mut water = Shallow::new(gpu, settings, floor.clone(), |_| 0.0).expect("good settings");
        water.splash(Vec2::splat(0.5 * cells as f32), 10.0, 0.1);
        let name = format!("Shallow water, {name}");
        steps(gpu, &name, &[cells; 2], |encoder, steps| {
            water.encode(gpu, encoder, steps)
        });
    }
    let settings = DeepSettings::new([cells; 2], 0.1);
    let mut water = Deep::new(gpu, settings).expect("good settings");
    steps(gpu, "Deep water", &[cells; 2], |encoder, steps| {
        water.encode(gpu, encoder, steps)
    });
}

/// Send a wave across a box that wraps around and is `many` waves wide, once along an axis and
/// once slanted, and see how far it is from where it should be after 12 times its length.
fn one_wave<D: Dim>(gpu: &GpuContext, stencil: Stencil, many: u32, each: u32) {
    const LENGTHS: f64 = 12.0;
    let cells = many * each;
    let spacing = 1.0 / f64::from(cells);
    let slanted = match D::AXES {
        2 => [many * 3 / 4, many * 2 / 3, 0],
        _ => [many * 5 / 8, many * 5 / 8, many / 2],
    };
    let mut worst: f64 = 0.0;
    let (mut taken, mut count) = (0.0, 0);
    for waves in [[many, 0, 0], slanted] {
        let mut settings = closed::<D>(stencil, spacing as f32);
        settings.media = vec![Medium::Fluid {
            density: 1.0,
            speed: 1.0,
        }];
        settings.time_step = 0.8 * settings.longest_time_step(spacing as f32);
        let turns = libm::sqrt(waves.iter().map(|&n| f64::from(n * n)).sum::<f64>());
        let time = LENGTHS / turns;
        count = libm::ceil(time / f64::from(settings.time_step)) as u32;
        settings.time_step = (time / f64::from(count)) as f32;
        let map = Map::<D>::new(D::per_axis(|_| cells), spacing as f32);
        let all = map.cells().len();
        // A wave of these turns, from the middles of the cells or half a cell below them along
        // an axis: its cosine and its sine.
        let wave = |below: Option<usize>, turned: f64| {
            let lines: [Vec<[f64; 2]>; 3] = std::array::from_fn(|axis| {
                let long = if axis < D::AXES { cells } else { 1 };
                let first = if below == Some(axis) { 0.0 } else { 0.5 };
                let line = (0..long).map(|i| {
                    let along = f64::from(waves[axis]) * (f64::from(i) + first) * spacing;
                    let turns = along - if axis == 0 { turned } else { 0.0 };
                    let (sin, cos) = libm::sincos(TAU * turns);
                    [cos, sin]
                });
                line.collect()
            });
            let times =
                |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
            let [x, y, z] = lines;
            (0..all).map(move |i| {
                let slice = times(z[i / x.len() / y.len()], y[i / x.len() % y.len()]);
                times(slice, x[i % x.len()])
            })
        };
        let mut start: Vec<f32> = wave(None, 0.0).map(|[cos, _]| cos as f32).collect();
        let before = -0.5 * f64::from(settings.time_step) * turns;
        for (axis, many) in waves.iter().enumerate().take(D::AXES) {
            let part = f64::from(*many) / turns;
            start.extend(wave(Some(axis), before).map(|[cos, _]| (part * cos) as f32));
        }
        let mut sound = Sound::new(gpu, settings, map).expect("good settings");
        milliseconds(gpu, |encoder| {
            sound.encode_values(gpu, encoder, &start).expect("it fits");
        });
        let mut left = count;
        taken = 0.0;
        while left > 0 {
            let some = left.min(100);
            left -= some;
            taken += milliseconds(gpu, |encoder| sound.encode(gpu, encoder, some));
        }
        let got = read(gpu, sound.values(), all);
        let (mut along, mut aside) = (0.0, 0.0);
        for ([cos, sin], got) in wave(None, LENGTHS).zip(got) {
            along += got * cos;
            aside += got * sin;
        }
        worst = worst.max((libm::atan2(aside, along) / TAU / LENGTHS).abs());
    }
    let name = match stencil {
        Stencil::Simple => "simple".to_owned(),
        Stencil::Wide { shortest } => format!("wide, for {shortest} cells and more"),
    };
    println!(
        "| {}D | {name} | {each} | {:.1} | {count} | {:.2}% | {taken:.0} |",
        D::AXES,
        libm::pow(f64::from(cells), D::AXES as f64) / 1e6,
        100.0 * worst
    );
}

/// A warm spot next to a metal ball in something that conducts 50 times worse.
fn warm(gpu: &GpuContext) {
    let cells = 128;
    let mut map = Map::<D2>::new([cells; 2], 1.0);
    map.fill(
        1,
        &Shape::Ball {
            centre: Vec2::new(80.0, 64.0),
            radius: 10.0,
        },
    );
    let substance = |conductivity| Substance::Conductor {
        conductivity,
        capacity: 1.0,
        power: 0.0,
    };
    let mut settings = HeatSettings::new(vec![substance(1.0), substance(50.0)], 1.0);
    let start: Vec<f32> = (0..cells * cells)
        .map(|i| {
            let [x, y] = [i % cells, i / cells].map(f64::from);
            let square = (x - 45.0) * (x - 45.0) + (y - 60.0) * (y - 60.0);
            libm::exp(-square / 240.0) as f32
        })
        .collect();
    let time = 160.0;
    let mut run = |stepping, steps: u32| {
        settings.stepping = stepping;
        settings.time_step = (time / f64::from(steps)) as f32;
        let mut heat = Heat::new(gpu, settings.clone(), map.clone()).expect("good settings");
        milliseconds(gpu, |encoder| {
            heat.encode_values(gpu, encoder, &start).expect("it fits");
        });
        let mut taken = 0.0;
        let mut left = steps;
        while left > 0 {
            let some = left.min(500);
            left -= some;
            taken += milliseconds(gpu, |encoder| heat.encode(gpu, encoder, some));
        }
        let got = read(gpu, heat.values(), start.len());
        (got, heat.stages() as u32 * steps, taken)
    };
    let (exact, ..) = run(Stepping::Gegenbauer, 1600);
    let mut row = |name: &str, stepping, steps| {
        let (got, passes, taken) = run(stepping, steps);
        let off = got.iter().zip(&exact).map(|(a, b)| (a - b).abs());
        let off = off.fold(0.0, f64::max);
        println!("| {name} | {steps} | {passes} | {off:.1e} | {taken:.1} |");
    };
    // It cuts each step into as many as it needs.
    row("Simple (Euler)", Stepping::Simple, 128);
    for steps in [2, 8, 32, 128] {
        row("RKL2", Stepping::Legendre, steps);
    }
    for steps in [2, 8, 32, 128] {
        row("RKG2(3/2)", Stepping::Gegenbauer, steps);
    }
}

/// Water that sways in a round bowl (Thacker 1981), off after two turns by its volume.
fn bowl(gpu: &GpuContext, flow: Flow, cells: u32) {
    let (deep, wide, aside) = (0.1_f64, 1.0_f64, 0.5_f64);
    let bed = move |at: Vec2| {
        let square = f64::from((at - Vec2::splat(2.0)).length_squared());
        -deep * (1.0 - square / (wide * wide))
    };
    let floor = Floor::sea([cells; 2], 4.0 / cells as f32, |at| bed(at) as f32);
    let mut settings = ShallowSettings::new(&floor, 0.15);
    settings.flow = flow;
    let turn = libm::sqrt(2.0 * f64::from(settings.gravity) * deep) / wide;
    let surface = |at: Vec2, time: f64| {
        let [x, z] = [at.x - 2.0, at.y - 2.0].map(f64::from);
        let (sin, cos) = libm::sincos(turn * time);
        aside * deep / (wide * wide) * (2.0 * x * cos + 2.0 * z * sin - aside)
    };
    let time = 2.0 * TAU / turn;
    let steps = libm::ceil(time / f64::from(settings.time_step)) as u32;
    settings.time_step = (time / f64::from(steps)) as f32;
    let places: Vec<Vec2> = floor.places().collect();
    let level = |at: &Vec2| surface(*at, 0.0).max(bed(*at));
    let mut start: Vec<f32> = places.iter().map(|at| level(at) as f32).collect();
    start.extend(places.iter().map(|_| 0.0));
    let flows = places
        .iter()
        .map(|at| (level(at) - bed(*at)) * aside * turn);
    start.extend(flows.map(|flow| flow as f32));
    let mut water = Shallow::new(gpu, settings, floor, |_| 0.0).expect("good settings");
    milliseconds(gpu, |encoder| {
        water.encode_values(gpu, encoder, &start).expect("it fits");
    });
    let mut left = steps;
    let mut taken = 0.0;
    while left > 0 {
        let some = left.min(200);
        left -= some;
        taken += milliseconds(gpu, |encoder| water.encode(gpu, encoder, some));
    }
    let got = read(gpu, water.values(), places.len());
    let (mut off, mut all) = (0.0, 0.0);
    for (at, got) in places.iter().zip(got) {
        let expected = surface(*at, time).max(bed(*at));
        off += (got - expected).abs();
        all += expected - bed(*at);
    }
    let name = if flow == Flow::Simple {
        "simple"
    } else {
        "sharp"
    };
    println!(
        "| {name} | {cells} × {cells} | {steps} | {:.2}% | {taken:.1} |",
        100.0 * off / all
    );
}

fn main() {
    let software = std::env::args().any(|argument| argument == "--software");
    let gpu = GpuContext::new_headless(software).expect("a Vulkan device");
    println!(
        "Adapter: {}, driver {} {}",
        gpu.adapter_info.name, gpu.adapter_info.driver, gpu.adapter_info.driver_info
    );
    let (flat, deep, finest) = if software {
        (256, 48, 1)
    } else {
        (2048, 256, 4)
    };

    println!("\n| Field | Cells | Step (ms) | Billion cells a second |");
    println!("| --- | --- | --- | --- |");
    waves::<D2>(&gpu, flat);
    waves::<D3>(&gpu, deep);
    heat::<D2>(&gpu, flat);
    heat::<D3>(&gpu, deep);
    water(&gpu, flat);

    println!("\nLight in matter that fills everything, with closed edges and wide slopes:");
    println!("\n| Field | Cells | Step (ms) | Billion cells a second |");
    println!("| --- | --- | --- | --- |");
    rich::<D2>(&gpu, flat);
    rich::<D3>(&gpu, deep);
    for cells in [flat / 4, flat / 2, flat] {
        beams(&gpu, cells);
    }

    let [wide, narrow] = if software { [16, 6] } else { [128, 32] };
    println!("\nA wave that goes 12 times its length, in a square {wide} waves wide");
    println!("or a cube {narrow} waves wide:");
    println!("\n|  | Slopes | Cells in a wave | Million cells | Steps | Off by | Time (ms) |");
    println!("| --- | --- | --- | --- | --- | --- | --- |");
    for each in [8, 12, 16, 24, 32] {
        one_wave::<D2>(&gpu, Stencil::Simple, wide, each);
    }
    let better = [(2.5, 3), (4.0, 4), (5.0, 5), (6.0, 6)];
    for (shortest, each) in better {
        one_wave::<D2>(&gpu, Stencil::Wide { shortest }, wide, each);
    }
    for each in [6, 8, 12] {
        one_wave::<D3>(&gpu, Stencil::Simple, narrow, each);
    }
    for (shortest, each) in better {
        one_wave::<D3>(&gpu, Stencil::Wide { shortest }, narrow, each);
    }

    println!("\nA warm spot that spreads next to a metal ball, on 128 × 128 cells:");
    println!("\n| Steps by | Steps | Passes | Off by at most | Time (ms) |");
    println!("| --- | --- | --- | --- | --- |");
    warm(&gpu);

    println!("\nWater that sways in a bowl, after two turns:");
    println!("\n| Flow | Cells | Steps | Off by | Time (ms) |");
    println!("| --- | --- | --- | --- | --- |");
    for cells in [64, 128, 256, 512, 1024].into_iter().take(1 + finest) {
        bowl(&gpu, Flow::Simple, cells);
    }
    for cells in [32, 64, 128, 256].into_iter().take(1 + finest) {
        bowl(&gpu, Flow::Sharp, cells);
    }
}
