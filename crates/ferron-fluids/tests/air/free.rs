//! Bodies that the air moves.

use ferron_core::glam::{Mat3, Quat, Vec3};
use ferron_fluids::air::{Air, AirSettings, Free, Motion, Shape, Solid, Storage};
use ferron_fluids::{D2, D3, Dim};
use ferron_gpu::GpuContext;

use crate::bodies::{block, long, totals};
use crate::common::{endless, gpu};

/// The mass of the block, if it is `density` times as dense as the air, and its inertia.
fn heft<D: Dim>(density: f32) -> (f32, Mat3) {
    let [x, y, z] = [8.4, 6.2, 6.8];
    let mass = density * x * y * if D::AXES == 2 { 1.0 } else { z };
    let squares = Vec3::new(y * y + z * z, x * x + z * z, x * x + y * y);
    (mass, Mat3::from_diagonal(squares * mass / 12.0))
}

/// Let the block fly for some steps, and return its velocity and spin after each of them.
fn fly<D: Dim>(
    gpu: &GpuContext,
    air: &mut Air<D>,
    density: f32,
    (velocity, spin): (D::Vec, Vec3),
    pull: D::Vec,
    steps: usize,
) -> Vec<(D::Vec, Vec3)> {
    let (mass, inertia) = heft::<D>(density);
    let mut shape = block::<D>();
    shape.place = D::vec(|axis| air.settings().cells[axis] as f32 / 2.0 + 0.3);
    let mut motion = Motion {
        velocity,
        centre: shape.place,
        spin: spin.to_array(),
    };
    let mut out = vec![];
    for _ in 0..steps {
        let turn = Mat3::from_quat(Quat::from_array(shape.turn));
        let free = Free {
            inverse_mass: D::vec(|_| 1.0 / mass),
            inverse_inertia: turn * inertia.inverse() * turn.transpose(),
            pull,
            twist: Vec3::ZERO,
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        air.set_free(gpu, &mut encoder, &[Some(free)]);
        air.set_motions(gpu, &mut encoder, &[motion]);
        air.set_shapes(gpu, &mut encoder, &[shape]);
        air.encode(&mut encoder, 1);
        gpu.queue.submit(Some(encoder.finish()));
        let now = air.read_motions(gpu).expect("the device works")[0];
        let spin = Vec3::from_array(now.spin);
        shape.place = shape.place + now.velocity;
        let half = 0.5 * spin;
        let by = Quat::from_xyzw(half.x, half.y, half.z, 1.0).normalize();
        shape.turn = (by * Quat::from_array(shape.turn)).to_array();
        motion = Motion {
            centre: shape.place,
            ..now
        };
        out.push((now.velocity, spin));
    }
    out
}

fn still<D: Dim>(gpu: &GpuContext, cells: u32, storage: Storage) -> Air<D> {
    let settings = AirSettings {
        storage,
        ..endless::<D>(D::per_axis(|_| cells), 0.005)
    };
    Air::new(gpu, settings, 1, |_| (D::vec(|_| 0.0), 0.0)).expect("the settings are fine")
}

/// A body that is much lighter than the air in its place is stopped at once, and never thrown
/// back. All of its momentum is in the air then.
#[test]
fn a_thrown_body_gives_its_momentum_to_the_air() {
    fn check<D: Dim>(gpu: &GpuContext, storage: Storage, density: f32, steps: usize) {
        let mut air = still::<D>(gpu, if D::AXES == 2 { 32 } else { 24 }, storage);
        let velocity = D::vec(|axis| [0.05, 0.02, 0.03][axis]);
        let spin = Vec3::new(0.0, 0.0, 0.004);
        let calm = D::vec(|_| 0.0);
        let path = fly(gpu, &mut air, density, (velocity, spin), calm, steps);
        let mass = f64::from(heft::<D>(density).0);
        let momentum = |v: D::Vec| D::dvec(|axis| f64::from(v[axis]) * mass);
        let (last, before) = (path[steps - 1].0, momentum(velocity));
        let after = totals(gpu, &air).1 + momentum(last);
        let lost = long::<D>(after - before) / long::<D>(before);
        let size = |v: D::Vec| long::<D>(D::dvec(|axis| f64::from(v[axis])));
        // How much its speed went up and down in all.
        let mut way = size(path[0].0 - velocity);
        way += path.windows(2).map(|p| size(p[1].0 - p[0].0)).sum::<f64>();
        way /= size(velocity);
        println!(
            "{}D, {storage:?}, {density} times as dense: {:.3} of the speed left, changed by \
             {way:.3} in all, lost {lost:.1e} of the momentum",
            D::AXES,
            size(last) / size(velocity)
        );
        // Sound that still goes back and forth has some on its way to the body.
        assert!(lost < 0.01);
        assert!(way < 1.6);
    }
    let gpu = gpu();
    for density in [0.01, 0.3, 4.0] {
        check::<D2>(&gpu, Storage::Full, density, 200);
    }
    check::<D3>(&gpu, Storage::Half, 0.05, 80);
}

/// The same for its spin, as long as the sound of it hasn't gone around the box.
#[test]
fn a_spinning_body_gives_its_spin_to_the_air() {
    let gpu = gpu();
    let mut air = still::<D2>(&gpu, 64, Storage::Full);
    let start = (D2::vec(|_| 0.0), Vec3::new(0.0, 0.0, 0.01));
    let path = fly(&gpu, &mut air, 0.02, start, D2::vec(|_| 0.0), 40);
    let inertia = heft::<D2>(0.02).1.z_axis.z;
    let mut sum = 0.0;
    let flow = air.read_flow(&gpu).expect("the device works");
    let solids: Vec<u32> =
        ferron_gpu::read_buffer(&gpu, air.solids(), flow.len()).expect("the device works");
    for (i, ((velocity, pressure), solid)) in flow.iter().zip(&solids).enumerate() {
        if *solid as i16 > 0 {
            let x = (i % 64) as f32 + 0.5 - 32.3;
            let y = (i / 64) as f32 + 0.5 - 32.3;
            sum += f64::from((x * velocity.y - y * velocity.x) * (1.0 + 3.0 * pressure));
        }
    }
    let before = f64::from(inertia * start.1.z);
    let after = sum + f64::from(inertia * path[39].1.z);
    println!(
        "{:.3} of the spin left, {:.4} of the momentum",
        path[39].1.z / start.1.z,
        after / before
    );
    assert!((after / before - 1.0).abs() < 0.02);
}

/// A body that is too heavy to be moved is no different from one that the program moves.
#[test]
fn a_heavy_body_moves_as_the_program_says() {
    let gpu = gpu();
    let run = |free: bool| {
        let mut air = still::<D2>(&gpu, 24, Storage::Full);
        let velocity = D2::vec(|axis| [0.04, 0.02][axis]);
        let mut shape = block::<D2>();
        for i in 0..50 {
            shape.place += velocity;
            let motion = Motion {
                velocity,
                centre: shape.place,
                spin: [0.0; 3],
            };
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            air.set_motions(&gpu, &mut encoder, &[motion]);
            if free && i > 0 {
                let heavy = Free {
                    inverse_mass: D2::vec(|_| 0.0),
                    inverse_inertia: Mat3::ZERO,
                    pull: D2::vec(|_| 0.0),
                    twist: Vec3::ZERO,
                };
                air.set_free(&gpu, &mut encoder, &[Some(heavy)]);
            }
            air.set_shapes(&gpu, &mut encoder, &[shape]);
            air.encode(&mut encoder, 1);
            gpu.queue.submit(Some(encoder.finish()));
        }
        air.read_flow(&gpu).expect("the device works")
    };
    let (told, free) = (run(false), run(true));
    let off = told
        .iter()
        .zip(&free)
        .map(|(a, b)| f64::from((a.0 - b.0).length()))
        .fold(0.0, f64::max);
    println!("the air is off by {off:.1e}");
    assert!(off < 1e-6);
}

/// It doesn't matter how the steps are divided, and a body that is let go falls at once.
#[test]
fn steps_can_be_divided() {
    let gpu = gpu();
    let (mass, inertia) = heft::<D3>(0.2);
    let run = |parts: &[u32]| {
        let mut air = still::<D3>(&gpu, 24, Storage::Full);
        let shape = block::<D3>();
        let free = Free {
            // It can't move along x.
            inverse_mass: D3::vec(|axis| if axis == 0 { 0.0 } else { 1.0 / mass }),
            inverse_inertia: inertia.inverse(),
            pull: D3::vec(|axis| if axis == 1 { -1e-3 } else { 0.0 }),
            twist: Vec3::new(0.0, 0.0, 1e-4),
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let motion = Motion {
            velocity: D3::vec(|_| 0.0),
            centre: shape.place,
            spin: [0.0; 3],
        };
        air.set_motions(&gpu, &mut encoder, &[motion]);
        air.set_free(&gpu, &mut encoder, &[Some(free)]);
        air.set_shapes(&gpu, &mut encoder, &[shape]);
        for part in parts {
            air.encode(&mut encoder, *part);
        }
        gpu.queue.submit(Some(encoder.finish()));
        air.read_motions(&gpu).expect("the device works")[0]
    };
    let (one, many) = (run(&[12]), run(&[1, 5, 2, 4]));
    println!("it falls with {:?}", one.velocity);
    assert_eq!(one, many);
    assert_eq!(one.velocity.x, 0.0);
    assert!(one.velocity.y < -1e-3 && one.velocity.y > -12e-3);
}

/// Solids that stay, and other bodies, are next to a free one without disturbing it.
#[test]
fn free_bodies_and_others_share_the_air() {
    let gpu = gpu();
    let mut air = still::<D2>(&gpu, 32, Storage::Full);
    let settings = air.settings().clone();
    air = Air::new(&gpu, settings, 40, |_| (D2::vec(|_| 0.0), 0.0)).expect("the settings are fine");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    air.set_solids(&gpu, &mut encoder, |place| Solid {
        distance: place.y - 4.0,
        body: 0,
    });
    let light = Free {
        inverse_mass: D2::vec(|_| 1.0),
        inverse_inertia: Mat3::IDENTITY,
        pull: D2::vec(|_| 0.0),
        twist: Vec3::ZERO,
    };
    let mut free = vec![None; 40];
    free[37] = Some(light);
    let ball = |x: f32, body: u32| Shape::<D2> {
        form: ferron_fluids::air::Form::Ball { radius: 3.0 },
        place: D2::vec(|axis| [x, 9.0][axis]),
        turn: [0.0, 0.0, 0.0, 1.0],
        body,
    };
    let mut motions = vec![
        Motion {
            velocity: D2::vec(|_| 0.0),
            centre: D2::vec(|_| 0.0),
            spin: [0.0; 3],
        };
        40
    ];
    motions[37].centre = ball(20.0, 37).place;
    motions[3].centre = ball(10.0, 3).place;
    motions[3].velocity = D2::vec(|axis| [0.05, 0.0][axis]);
    air.set_free(&gpu, &mut encoder, &free);
    air.set_motions(&gpu, &mut encoder, &motions);
    air.set_shapes(&gpu, &mut encoder, &[ball(10.0, 3), ball(20.0, 37)]);
    air.encode(&mut encoder, 40);
    gpu.queue.submit(Some(encoder.finish()));
    let after = air.read_motions(&gpu).expect("the device works");
    let forces = air.read_forces(&gpu).expect("the device works");
    println!(
        "pushed with {:?}, moves with {:?}",
        forces[3].force, after[37].velocity
    );
    // One pushes the air, and the other goes along.
    assert_eq!(after[3], motions[3]);
    assert!(forces[3].force.x < 0.0);
    assert!(after[37].velocity.x > 1e-3 && after[37].velocity.x < 0.05);
    let given = forces[37].force.x * 40.0;
    assert!((given - f64::from(after[37].velocity.x)).abs() < 1e-5);
    assert_eq!(after[20].velocity, D2::vec(|_| 0.0));
}
