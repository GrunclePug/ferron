//! Shocks and tubes against exact answers and published ones.

use ferron_gpu::GpuContext;
use ferron_plasma::known::FastTube;
use ferron_plasma::{Edge, Method, Settings, Slopes, Solver, Start, State, Steps};

#[path = "shared/run.rs"]
mod shared;

use shared::{gas, gpu, numbers, start, until};

const OPEN: [[Edge; 2]; 3] = [[Edge::Open; 2], [Edge::Wrap; 2], [Edge::Wrap; 2]];

/// Gas in a tube along x from -0.5 to 0.5 times `long` after two halves met in the middle.
fn tube(
    gpu: &GpuContext,
    mut settings: Settings,
    [left, right]: [State; 2],
    time: f64,
) -> Vec<State> {
    settings = settings.between(OPEN);
    let cells = settings.cells()[0];
    let spacing = {
        let ferron_plasma::World::Flat { spacing, .. } = settings.world else {
            unreachable!("a tube is flat");
        };
        spacing
    };
    let middle = 0.5 * f64::from(cells) * spacing;
    let halves = move |[x, _, _]: [f64; 3]| if x < middle { left } else { right };
    let begin = Start::new(&halves).field([left.field[0], 0.0, 0.0]);
    let mut plasma = start(gpu, settings, &begin);
    until(gpu, &mut plasma, time);
    gas(gpu, &plasma)
}

fn state(density: f64, pressure: f64, speed: [f64; 3], field: [f64; 3]) -> State {
    State {
        density,
        pressure,
        speed,
        field,
    }
}

const METHODS: [Method; 3] = [
    Method {
        solver: Solver::Simple,
        slopes: Slopes::Linear,
        corners: ferron_plasma::Corners::Upwind,
        steps: Steps::Middle,
    },
    Method {
        solver: Solver::Full,
        slopes: Slopes::Linear,
        corners: ferron_plasma::Corners::Upwind,
        steps: Steps::Middle,
    },
    Method {
        solver: Solver::Full,
        slopes: Slopes::Curved,
        corners: ferron_plasma::Corners::Upwind,
        steps: Steps::Three,
    },
];

/// Pressure that lets fast gas go, without a field across the tube: the first of the tubes of
/// Komissarov (1999), and a weaker one.
#[test]
fn fast_tubes_against_the_exact_answer() {
    let gpu = gpu();
    for (tube_of, along, time, most) in [
        (
            FastTube {
                left: [1.0, 1000.0],
                right: [0.1, 1.0],
                heat_ratio: 4.0 / 3.0,
            },
            1.0,
            0.4,
            [0.15, 0.11],
        ),
        (
            FastTube {
                left: [10.0, 13.33],
                right: [1.0, 0.1],
                heat_ratio: 5.0 / 3.0,
            },
            0.5,
            0.4,
            [0.03, 0.02],
        ),
    ] {
        for (n, method) in METHODS.into_iter().enumerate() {
            let off = [200, 400].map(|cells| {
                let mut settings = Settings::fast([cells, 1, 1], 1.0 / f64::from(cells));
                settings.heat_ratio = tube_of.heat_ratio;
                settings.method = method;
                settings.courant = 0.5;
                let half = |[density, pressure]: [f64; 2]| {
                    state(density, pressure, [0.0; 3], [along, 0.0, 0.0])
                };
                let halves = [half(tube_of.left), half(tube_of.right)];
                let found = tube(&gpu, settings, halves, time);
                let mut off = 0.0;
                let mut all = 0.0;
                for (i, q) in found.iter().enumerate() {
                    let x = (i as f64 + 0.5) / f64::from(cells) - 0.5;
                    let exact = tube_of.at(x / time);
                    off += libm::fabs(q.density - exact.density);
                    all += exact.density;
                }
                off / all
            });
            println!("{tube_of:?} {method:?}: density off by {off:.4?}");
            assert!(off[1] < most[usize::from(n > 0)] && off[1] < 0.75 * off[0]);
        }
    }
}

/// Fast and slow shocks from the table of Komissarov (1999). They move as they are.
#[test]
fn fast_shocks_go_on() {
    let gpu = gpu();
    for (name, left, right, speed, time) in [
        (
            "fast shock",
            state(1.0, 1.0, [25.0, 0.0, 0.0], [20.0, 25.02, 0.0]),
            state(25.48, 367.5, [1.091, 0.3923, 0.0], [20.0, 49.0, 0.0]),
            0.2,
            2.5,
        ),
        (
            "slow shock",
            state(1.0, 10.0, [1.53, 0.0, 0.0], [10.0, 18.28, 0.0]),
            state(3.323, 55.36, [0.9571, -0.6822, 0.0], [10.0, 14.49, 0.0]),
            0.5,
            2.0,
        ),
    ] {
        for method in METHODS {
            let cells = 200;
            let long = 4.0;
            let mut settings = Settings::fast([cells, 1, 1], long / f64::from(cells));
            settings.heat_ratio = 4.0 / 3.0;
            settings.method = method;
            settings.courant = 0.5;
            let found = tube(&gpu, settings, [left, right], time);
            // Where the density is halfway between both sides.
            let half = 0.5 * (left.density + right.density);
            let place = found
                .iter()
                .position(|q| q.density > half)
                .expect("there is a shock");
            let spacing = long / f64::from(cells);
            let moved = (place as f64) * spacing - 0.5 * long;
            // Between both, away from the shock and from what the start left behind.
            let mut worst = 0.0;
            for (i, q) in found.iter().enumerate() {
                let far = i.abs_diff(place);
                if far < 8 {
                    continue;
                }
                let exact = if i < place { left } else { right };
                worst = f64::max(worst, libm::fabs(q.density / exact.density - 1.0));
            }
            println!(
                "{name} {method:?}: went {moved:.3} of {:.3}, density off by up to {worst:.4}",
                speed * time
            );
            assert!(libm::fabs(moved - speed * time) < 2.5 * spacing);
            // Curved slopes leave more ripples behind a shock that moves slowly.
            let most = if method.slopes == Slopes::Curved {
                0.13
            } else {
                0.05
            };
            assert!(worst < most);
        }
    }
}

/// What goes through a jump that moves with `speed` is the same on both sides.
fn jump(a: &State, b: &State, speed: f64, ratio: f64) -> f64 {
    let flows = |q: &State| {
        let (u, b) = (q.speed, q.field);
        let square = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
        let motion = 0.5 * q.density * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        let all = q.pressure + 0.5 * square;
        let energy = q.pressure / (ratio - 1.0) + motion + 0.5 * square;
        let work = u[0] * b[0] + u[1] * b[1] + u[2] * b[2];
        [
            q.density * (u[0] - speed),
            q.density * u[0] * (u[0] - speed) + all - b[0] * b[0],
            q.density * u[1] * (u[0] - speed) - b[0] * b[1],
            energy * (u[0] - speed) + all * u[0] - b[0] * work,
            b[1] * (u[0] - speed) - b[0] * u[1],
        ]
    };
    let (x, y) = (flows(a), flows(b));
    (0..5).fold(0.0, |most, k| f64::max(most, libm::fabs(x[k] - y[k])))
}

/// The tube of Brio and Wu (1988): its steps have to keep mass, momentum, energy and field, and a
/// finer grid has to come closer to a very fine one.
#[test]
fn a_slow_tube_of_brio_and_wu() {
    let gpu = gpu();
    let left = state(1.0, 1.0, [0.0; 3], [0.75, 1.0, 0.0]);
    let right = state(0.125, 0.1, [0.0; 3], [0.75, -1.0, 0.0]);
    let run = |cells: u32, method: Method| {
        let mut settings = Settings::slow([cells, 1, 1], 1.0 / f64::from(cells));
        settings.heat_ratio = 2.0;
        settings.method = method;
        settings.courant = 0.6;
        tube(&gpu, settings, [left, right], 0.1)
    };
    let fine = run(3200, METHODS[1]);
    // The flat pieces around the contact and the slow shock.
    let at = |x: f64| fine[((x + 0.5) * 3200.0) as usize];
    let (before, behind, outside) = (at(0.03), at(0.10), at(0.2));
    println!("{before:.4?}\n{behind:.4?}\n{outside:.4?}");
    let contact = 0.5 * (before.speed[0] + behind.speed[0]);
    assert!(jump(&before, &behind, contact, 2.0) < 0.01);
    let speed = (outside.density * outside.speed[0] - behind.density * behind.speed[0])
        / (outside.density - behind.density);
    let off = jump(&behind, &outside, speed, 2.0);
    println!("contact at {contact:.4}, slow shock at {speed:.4}, which keeps all but {off:.4}");
    assert!(off < 0.01);
    for method in METHODS {
        let off = [200, 400].map(|cells: u32| {
            let found = run(cells, method);
            let some = 3200 / cells as usize;
            let mut sum = 0.0;
            for (i, q) in found.iter().enumerate() {
                let part = &fine[i * some..(i + 1) * some];
                let mean: f64 = part.iter().map(|q| q.density).sum::<f64>() / some as f64;
                sum += libm::fabs(q.density - mean) / f64::from(cells);
            }
            assert!(
                found
                    .iter()
                    .all(|q| numbers(q).iter().all(|part| part.is_finite()))
            );
            sum
        });
        println!("{method:?}: off by {off:.5?}");
        assert!(off[1] < 0.007 && off[1] < 0.75 * off[0]);
    }
}
