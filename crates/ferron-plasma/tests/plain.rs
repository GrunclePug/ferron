//! The graphics card does the same as the plain version on the processor.

use std::f64::consts::TAU;

use ferron_gpu::GpuContext;
use ferron_plasma::known::Torus;
use ferron_plasma::{
    Corners, Edge, Hole, Method, Plain, Plasma, Settings, Slopes, Solver, Start, State, Steps,
    World,
};

fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

fn run(gpu: &GpuContext, plasma: &mut Plasma, steps: u32) {
    for _ in 0..steps.div_ceil(20) {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        plasma.encode(gpu, &mut encoder, 20.min(steps));
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle().expect("the device works");
    }
}

/// The largest difference of each value in all cells, compared with its largest size.
fn apart(gpu: &GpuContext, settings: Settings, start: &Start<'_>, steps: u32) -> [f64; 4] {
    let mut plasma = Plasma::new(gpu, settings, start).expect("the settings are fine");
    let mut plain = Plain::<f64>::new(settings, start, 4).expect("the settings are fine");
    run(gpu, &mut plasma, steps);
    for _ in 0..steps {
        plain.advance(f64::MAX);
    }
    let found = plasma.read_gas(gpu).expect("it works");
    let mut off = [0.0_f64; 4];
    let mut size = [0.0_f64; 4];
    for (a, (_, b)) in found.iter().zip(plain.gas()) {
        let pairs = [
            vec![(a.density, b.density)],
            vec![(a.pressure, b.pressure)],
            a.speed.into_iter().zip(b.speed).collect(),
            a.field.into_iter().zip(b.field).collect(),
        ];
        for (k, pairs) in pairs.into_iter().enumerate() {
            for (a, b) in pairs {
                off[k] = off[k].max(libm::fabs(f64::from(a) - b));
                size[k] = size[k].max(libm::fabs(b));
            }
        }
    }
    assert_eq!(plasma.read_divergence(gpu).expect("it works"), 0);
    let progress = plasma.read_progress(gpu).expect("it works");
    assert!(libm::fabs(progress.time - plain.time()) < 1e-3 * plain.time());
    std::array::from_fn(|k| off[k] / size[k].max(1e-30))
}

fn methods() -> Vec<Method> {
    vec![
        Method::SIMPLE,
        Method::default(),
        Method {
            slopes: Slopes::Curved,
            steps: Steps::Three,
            ..Method::default()
        },
        Method {
            slopes: Slopes::Linear,
            solver: Solver::Simple,
            corners: Corners::Upwind,
            steps: Steps::Two,
        },
    ]
}

/// Gas that turns one way and field that turns another way, in up to 3D.
fn vortices([x, y, z]: [f64; 3]) -> State {
    State {
        density: 1.0 + 0.2 * libm::sin(TAU * x) * libm::cos(TAU * z),
        pressure: 0.6,
        speed: [
            -0.5 * libm::sin(TAU * y),
            0.5 * libm::sin(TAU * x),
            0.2 * libm::sin(TAU * (x + y)),
        ],
        field: [0.3, 0.1, 0.2],
    }
}

fn twisted([x, y, z]: [f64; 3]) -> [f64; 3] {
    [
        0.05 * libm::cos(TAU * (y + z)),
        0.02 * libm::sin(TAU * z),
        0.1 * libm::cos(2.0 * TAU * x) / 2.0 + 0.1 * libm::cos(TAU * y),
    ]
}

/// Nothing is off by more than this, compared with the largest value.
fn check(name: &str, off: [f64; 4], most: f64) {
    println!("{name}: density, pressure, speed and field are off by {off:?}");
    assert!(off.iter().all(|off| *off < most), "{name}: {off:?}");
}

fn in_flat_space(cells: [u32; 3]) {
    let gpu = gpu();
    let start = Start::new(&vortices)
        .potential(&twisted)
        .field([0.1, 0.0, 0.05]);
    for fast in [false, true] {
        for method in methods() {
            let spacing = 1.0 / f64::from(cells[0]);
            let settings = Settings {
                method,
                ..if fast {
                    Settings::fast(cells, spacing)
                } else {
                    Settings::slow(cells, spacing)
                }
            };
            let off = apart(&gpu, settings, &start, 10);
            check(&format!("{cells:?} fast {fast} {method:?}"), off, 1e-4);
        }
    }
}

#[test]
fn in_1d() {
    in_flat_space([32, 1, 1]);
}

#[test]
fn in_2d() {
    in_flat_space([24, 20, 1]);
}

#[test]
fn in_3d() {
    in_flat_space([12, 10, 8]);
}

#[test]
fn with_edges_and_all_else() {
    let gpu = gpu();
    let down = |[_, y, _]: [f64; 3]| y;
    let gas = |[x, y, z]: [f64; 3]| {
        let mut q = vortices([x, y, z]);
        q.density *= libm::exp(-y);
        q.pressure *= libm::exp(-y);
        q
    };
    let ground = |[x, _, z]: [f64; 3]| [0.1 * libm::sin(TAU * x), 0.0, 0.2 * libm::cos(TAU * z)];
    let start = Start::new(&gas)
        .potential(&twisted)
        .fall(&down)
        .drive(&ground);
    for cells in [[20, 24, 1], [10, 12, 8]] {
        for edges in [
            [[Edge::Open; 2], [Edge::Rooted, Edge::Open], [Edge::Wrap; 2]],
            [
                [Edge::Wall; 2],
                [Edge::Held, Edge::Wall],
                [Edge::Wall, Edge::Open],
            ],
        ] {
            let mut settings = Settings::slow(cells, 0.05).between(edges);
            settings.resistance = 0.001;
            let off = apart(&gpu, settings, &start, 20);
            check(&format!("{cells:?} {edges:?}"), off, 1e-4);
        }
    }
    let mut settings = Settings::slow([24, 20, 1], 0.05);
    settings.shear = Some(ferron_plasma::Shear {
        spin: 1.0,
        shear: 1.5,
    });
    let start = Start::new(&vortices).potential(&twisted);
    let off = apart(&gpu, settings, &start, 20);
    check("shear", off, 1e-4);
}

#[test]
fn around_a_hole() {
    let gpu = gpu();
    let torus = Torus::COMPARED;
    let gas = |[r, theta, phi]: [f64; 3]| {
        let mut q = torus.at(r, theta).unwrap_or(State {
            density: 1e-4,
            pressure: 1e-6,
            ..State::default()
        });
        q.pressure *= 1.0 + 0.2 * libm::cos(phi);
        q
    };
    let potential = |[r, theta, phi]: [f64; 3]| {
        let ring = torus
            .at(r, theta)
            .map_or(0.0, |q| (q.density - 0.2).max(0.0));
        [0.0, 0.0, 0.1 * ring * (1.0 + 0.1 * libm::cos(phi))]
    };
    let start = Start::new(&gas).potential(&potential);
    for cells in [[32, 24, 1], [16, 16, 32]] {
        for method in [Method::default(), methods()[2]] {
            let mut settings = Settings::hole(Hole {
                cells,
                spin: 0.9375,
                inner: 1.2,
                outer: 40.0,
                squeeze: 0.4,
                beyond: Edge::Open,
            });
            settings.method = method;
            assert!(matches!(settings.world, World::Hole(_)));
            let off = apart(&gpu, settings, &start, 20);
            check(&format!("{cells:?} {method:?}"), off, 1e-4);
        }
    }
}
