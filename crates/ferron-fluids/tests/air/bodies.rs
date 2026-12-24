//! Things that move through the air, and forces from outside.

use ferron_core::Rng;
use ferron_fluids::air::{Air, Collision, Force, Form, Motion, Shape, Solid, Storage, turned};
use ferron_fluids::{D2, D3, Dim};
use ferron_gpu::{GpuContext, read_buffer};

use crate::common::{endless, gpu, run};

/// Mass and momentum of all of the air, in units where a cell of still air has a mass of 1.
pub fn totals<D: Dim>(gpu: &GpuContext, air: &Air<D>) -> (f64, D::DVec) {
    let flow = air.read_flow(gpu).expect("the device works");
    // None of these boxes has sides, so there is nothing between the rows.
    let solids: Vec<u32> = read_buffer(gpu, air.solids(), flow.len()).expect("the device works");
    let (mut all, mut sum) = (0.0, D::dvec(|_| 0.0));
    for ((velocity, pressure), solid) in flow.iter().zip(&solids) {
        if *solid as i16 > 0 {
            // Sound goes a cell divided by the square root of 3 in a step.
            let mass = 1.0 + 3.0 * f64::from(*pressure);
            all += mass;
            sum += D::dvec(|axis| f64::from(velocity[axis]) * mass);
        }
    }
    (all, sum)
}

pub fn long<D: Dim>(vector: D::DVec) -> f64 {
    D::dot(vector, vector).sqrt()
}

fn quarter(axis: usize, a: f32, b: f32) -> f32 {
    [a, b, 0.4 * a][axis]
}

/// A step of a body: say how fast it is, move it there, and let the air go on.
fn step<D: Dim>(gpu: &GpuContext, air: &mut Air<D>, shape: Shape<D>, velocity: D::Vec) -> Force<D> {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let motion = Motion {
        velocity,
        centre: shape.place,
        spin: [0.0; 3],
    };
    air.set_motions(gpu, &mut encoder, &[motion]);
    air.set_shapes(gpu, &mut encoder, &[shape]);
    air.encode(&mut encoder, 1);
    gpu.queue.submit(Some(encoder.finish()));
    air.read_forces(gpu).expect("the device works")[0]
}

pub fn block<D: Dim>() -> Shape<D> {
    Shape {
        form: Form::Block {
            half: D::vec(|axis| [4.2, 3.1, 3.4][axis]),
            round: 1.0,
        },
        place: D::vec(|axis| [12.3, 11.9, 12.2][axis]),
        turn: turned(0.4),
        body: 0,
    }
}

#[test]
fn a_body_that_rides_along_does_not_disturb_the_air() {
    fn check<D: Dim>(gpu: &GpuContext, storage: Storage) {
        let velocity = D::vec(|axis| quarter(axis, 0.05, -0.02));
        let mut settings = endless::<D>(D::per_axis(|_| 24), 0.01);
        settings.storage = storage;
        let mut air =
            Air::new(gpu, settings, 1, |_| (velocity, 0.0)).expect("the settings are fine");
        let mut shape = block::<D>();
        // It goes around the edge of the box.
        shape.place[0] += 7.0;
        let mut worst = 0.0_f64;
        for _ in 0..60 {
            shape.place = shape.place + velocity;
            worst = worst.max(long::<D>(step(gpu, &mut air, shape, velocity).force));
        }
        let off = air
            .read_flow(gpu)
            .expect("the device works")
            .iter()
            .map(|(found, _)| long::<D>(D::dvec(|axis| f64::from(found[axis] - velocity[axis]))))
            .fold(0.0, f64::max);
        println!(
            "{}D, {storage:?}: speed off by {off:.1e}, force up to {worst:.1e}",
            D::AXES
        );
        assert!(off < 2e-4);
    }
    let gpu = gpu();
    check::<D2>(&gpu, Storage::Full);
    check::<D3>(&gpu, Storage::Full);
    check::<D2>(&gpu, Storage::Half);
}

/// What a body gets, the air loses. Some of it is always on its way to the body and doesn't count
/// for either, but that never becomes more.
#[test]
fn air_and_body_keep_their_momentum() {
    const PERIOD: u32 = 120;
    fn check<D: Dim>(gpu: &GpuContext, storage: Storage, periods: u32) {
        let mut settings = endless::<D>(D::per_axis(|_| 24), 0.02);
        settings.storage = storage;
        let mut air =
            Air::new(gpu, settings, 1, |_| (D::vec(|_| 0.0), 0.0)).expect("the settings are fine");
        let mut shape = block::<D>();
        let mut given = D::dvec(|_| 0.0);
        let mut most = 0.0_f64;
        let mut means = Vec::new();
        for period in 0..periods {
            let mut mean = D::dvec(|_| 0.0);
            for i in 0..PERIOD {
                let turn = i as f32 / PERIOD as f32 * std::f32::consts::TAU;
                let speed = [0.08 * libm::sinf(turn), 0.03 * libm::cosf(turn)];
                let velocity = D::vec(|axis| quarter(axis, speed[0], speed[1]));
                shape.place = shape.place + velocity;
                let force = step(gpu, &mut air, shape, velocity).force;
                // In the first step the body was not there before, so that is the start.
                given = if (period, i) == (0, 0) {
                    -totals(gpu, &air).1
                } else {
                    given + force
                };
                if i % 10 == 9 {
                    let now = totals(gpu, &air).1;
                    mean += (now + given) * (10.0 / f64::from(PERIOD));
                    most = most.max(long::<D>(now));
                }
            }
            means.push(mean);
        }
        let first = long::<D>(means[1]) / most;
        let last = long::<D>(means[means.len() - 1] - means[1]) / most;
        println!(
            "{}D, {storage:?}: on its way {first:.1e} of the most the air had, lost {last:.1e}",
            D::AXES
        );
        assert!(first < 0.02);
        assert!(last < 1e-3);
    }
    let gpu = gpu();
    check::<D2>(&gpu, Storage::Full, 8);
    check::<D2>(&gpu, Storage::Half, 8);
    check::<D3>(&gpu, Storage::Full, 3);
}

/// It makes no difference whether the body moves or the air.
#[test]
fn a_moving_body_feels_the_same_as_one_in_the_wind() {
    let gpu = gpu();
    let speed = 0.05;
    let mut drags = Vec::new();
    for moves in [true, false] {
        let settings = endless::<D2>([96, 48], 0.02);
        let wind = D2::vec(|axis| if axis == 0 && !moves { speed } else { 0.0 });
        let own = D2::vec(|axis| if axis == 0 && moves { -speed } else { 0.0 });
        let mut air = Air::new(&gpu, settings, 1, |_| (wind, 0.0)).expect("the settings are fine");
        let mut shape = Shape {
            form: Form::Ball { radius: 5.0 },
            place: D2::vec(|axis| [70.2, 24.0][axis]),
            turn: turned(0.0),
            body: 0,
        };
        let mut sums = [0.0; 3];
        for i in 0..900 {
            shape.place += own;
            sums[i / 300] += step(&gpu, &mut air, shape, own).force[0] / 300.0;
        }
        println!(
            "moves: {moves}, drag {:.6} {:.6} {:.6}",
            sums[0], sums[1], sums[2]
        );
        drags.push(sums);
    }
    for i in 0..3 {
        assert!((drags[0][i] / drags[1][i] - 1.0).abs() < 0.03);
    }
}

/// Shapes on the GPU are where the caller would put them.
#[test]
fn shapes_are_what_they_say() {
    let gpu = gpu();
    let settings = endless::<D3>([20; 3], 0.1);
    let nothing = |_| (D3::vec(|_| 0.0), 0.0);
    let words = |air: &Air<D3>| -> Vec<u32> {
        read_buffer(&gpu, air.solids(), 20 * 20 * 20).expect("the device works")
    };
    let place = [9.7, 10.2, 10.4];
    let from = |at: <D3 as Dim>::Vec| [0, 1, 2].map(|axis| at[axis] - place[axis]);
    let (sin, cos) = libm::sincosf(0.4);
    // Seen from the block, which is turned from x to y.
    let own = |[x, y, z]: [f32; 3]| [cos * x + sin * y, cos * y - sin * x, z];
    let length = |v: [f32; 3]| libm::sqrtf(v.iter().map(|x| x * x).sum());
    let ball = |at| length(from(at)) - 4.0;
    let capsule = |at| {
        let [x, y, z] = own(from(at));
        length([x, (y.abs() - 3.0).max(0.0), z]) - 2.5
    };
    let half = [4.0, 3.0, 2.0];
    let block = |at| {
        let v = own(from(at));
        let out = [0, 1, 2].map(|axis| v[axis].abs() - half[axis]);
        length(out.map(|x| x.max(0.0))) + out.into_iter().fold(f32::MIN, f32::max).min(0.0)
    };
    type Distance<'a> = &'a dyn Fn(<D3 as Dim>::Vec) -> f32;
    let forms = [
        (Form::<D3>::Ball { radius: 4.0 }, &ball as Distance<'_>),
        (
            Form::Capsule {
                half: 3.0,
                radius: 2.5,
            },
            &capsule,
        ),
        (
            Form::Block {
                half: half.into(),
                round: 0.0,
            },
            &block,
        ),
    ];
    for (form, distance) in forms {
        let [mut own, mut plain] = [0, 1]
            .map(|_| Air::new(&gpu, settings.clone(), 2, nothing).expect("the settings are fine"));
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let shape = Shape {
            form,
            place: place.into(),
            turn: turned(0.4),
            body: 1,
        };
        own.set_shapes(&gpu, &mut encoder, &[shape]);
        plain.set_solids(&gpu, &mut encoder, |at| Solid {
            distance: distance(at),
            body: 1,
        });
        gpu.queue.submit(Some(encoder.finish()));
        let off = words(&own)
            .iter()
            .zip(&words(&plain))
            .map(|(a, b)| {
                assert_eq!(a >> 31, b >> 31, "near something solid or not");
                ((*a as i16) as i32 - i32::from(*b as i16)).abs()
            })
            .max();
        println!("{form:?}: distances are at most {off:?} of 32768 off");
        assert!(off < Some(4));
    }
}

/// The air gets as much momentum as is put in.
#[test]
fn a_push_from_outside_ends_up_in_the_air() {
    fn check<D: Dim>(gpu: &GpuContext, storage: Storage, collision: Collision) {
        let mut settings = endless::<D>(D::per_axis(|_| 12), 0.05);
        settings.storage = storage;
        settings.collision = collision;
        settings.outside_push = true;
        // Other units than those of the grid.
        settings.cell_size = 0.5;
        settings.time_step = 0.1;
        settings.density = 1.3;
        settings.viscosity = 0.05 * 0.25 / 0.1;
        let mut air =
            Air::new(gpu, settings, 0, |_| (D::vec(|_| 0.0), 0.0)).expect("the settings are fine");
        let mut rng = Rng::new(3, 0);
        let cells = 12_usize.pow(D::AXES as u32);
        let pushes: Vec<D::Vec> = (0..cells)
            .map(|_| D::vec(|axis| 0.02 * rng.next_f32() - [0.0, 0.005, 0.015][axis]))
            .collect();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.record_write(&mut encoder, air.outside_push().expect("it is on"), &pushes);
        gpu.queue.submit(Some(encoder.finish()));
        run(gpu, &mut air, 100);
        let volume = libm::pow(0.5, D::AXES as f64);
        let mut wanted = D::dvec(|_| 0.0);
        for push in &pushes {
            wanted += D::dvec(|axis| f64::from(push[axis]) * volume * 100.0 * 0.1);
        }
        // Density from the pressure: `rho c^2 / 3`, with `c` the speed of a cell in a step.
        let mut found = D::dvec(|_| 0.0);
        for (velocity, pressure) in air.read_flow(gpu).expect("the device works") {
            let density = 1.3 + 3.0 * f64::from(pressure) / 25.0;
            found += D::dvec(|axis| f64::from(velocity[axis]) * density * volume);
        }
        // `read_flow` says how fast the air is in the middle of a step.
        let half = wanted * (0.5 / 100.0);
        let off = long::<D>(found - wanted - half) / long::<D>(wanted);
        println!("{}D, {storage:?}, {collision:?}: off by {off:.1e}", D::AXES);
        assert!(off < if storage == Storage::Full { 1e-5 } else { 1e-4 });
    }
    let gpu = gpu();
    check::<D2>(&gpu, Storage::Full, Collision::Cumulants);
    check::<D2>(&gpu, Storage::Half, Collision::OneRate);
    check::<D3>(&gpu, Storage::Full, Collision::Sharp);
}
