//! What has to stay the same: mass, momentum, and the result of the same run.

use ferron_core::Rng;
use ferron_fluids::air::{Air, AirError, Collision, Fan, Side, Solid, Storage};
use ferron_fluids::{D2, D3, Dim};
use ferron_gpu::GpuContext;

use crate::common::{endless, gpu, run};

/// Air that starts with a random speed in every cell.
fn rough<D: Dim>(gpu: &GpuContext, cells: u32, storage: Storage, push: f32) -> Air<D> {
    let mut settings = endless::<D>(D::per_axis(|_| cells), 0.001);
    settings.storage = storage;
    settings.collision = Collision::Sharp;
    settings.push = D::vec(|axis| if axis == 0 { push } else { 0.0 });
    let mut rng = Rng::new(5, 0);
    let count = cells.pow(D::AXES as u32);
    let speeds: Vec<[f32; 3]> = (0..count)
        .map(|_| std::array::from_fn(|_| 0.1 * (rng.next_f32() - 0.5)))
        .collect();
    let start = |at: D::Vec| {
        let cell = (0..D::AXES)
            .rev()
            .fold(0, |cell, axis| cell * cells as usize + at[axis] as usize);
        (D::vec(|axis| speeds[cell][axis]), 0.0)
    };
    Air::new(gpu, settings, 0, start).expect("the settings are fine")
}

/// Mean pressure and momentum along x.
fn totals<D: Dim>(gpu: &GpuContext, air: &Air<D>) -> (f64, f64) {
    let flow = air.read_flow(gpu).expect("the device works");
    let count = flow.len() as f64;
    let mass: f64 = flow.iter().map(|(_, p)| 3.0 * f64::from(*p)).sum();
    let momentum: f64 = flow
        .iter()
        .map(|(u, p)| (1.0 + 3.0 * f64::from(*p)) * f64::from(u[0]))
        .sum();
    (mass / count, momentum / count)
}

#[test]
fn mass_and_momentum_stay() {
    let gpu = gpu();
    fn check<D: Dim>(gpu: &GpuContext, cells: u32, storage: Storage, most: f64) {
        let mut air = rough::<D>(gpu, cells, storage, 1e-6);
        let before = totals(gpu, &air);
        run(gpu, &mut air, 1000);
        let after = totals(gpu, &air);
        let mass = after.0 - before.0;
        // Denser air gets as much more of the push, but there is none of that on average.
        let momentum = after.1 - before.1 - 1000.0 * 1e-6;
        println!(
            "{storage:?} in {}D: mass {mass:+.1e}, momentum {momentum:+.1e}",
            D::AXES
        );
        assert!(mass.abs() < most && momentum.abs() < most);
    }
    check::<D2>(&gpu, 32, Storage::Full, 1e-7);
    check::<D3>(&gpu, 12, Storage::Full, 1e-7);
    check::<D2>(&gpu, 32, Storage::Half, 2e-5);
    check::<D3>(&gpu, 12, Storage::Half, 2e-5);
}

#[test]
fn a_fan_pushes_as_much_as_it_should() {
    let gpu = gpu();
    let mut settings = endless::<D2>([32; 2], 0.01);
    settings.fans = vec![Fan {
        centre: D2::vec(|axis| [12.3, 17.9][axis]),
        radius: 3.0,
        push: D2::vec(|axis| [2e-4, 0.0][axis]),
    }];
    let mut air =
        Air::new(&gpu, settings, 0, |_| (D2::vec(|_| 0.0), 0.0)).expect("the settings are fine");
    run(&gpu, &mut air, 50);
    let momentum = totals(&gpu, &air).1 * 1024.0;
    // The area below a bell curve.
    let right = 50.0 * 2e-4 * std::f64::consts::PI * 9.0;
    println!("momentum {momentum:.6}, should be {right:.6}");
    assert!((momentum / right - 1.0).abs() < 1e-3);
}

#[test]
fn the_same_start_gives_the_same_end() {
    let gpu = gpu();
    let end = |storage: Storage, parts: [u32; 2]| {
        let mut air = rough::<D3>(&gpu, 12, storage, 0.0);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        air.set_solids(&gpu, &mut encoder, |at| Solid {
            distance: (0..3)
                .map(|a| (at[a] - 6.0) * (at[a] - 6.0))
                .sum::<f32>()
                .sqrt()
                - 2.3,
            body: 0,
        });
        gpu.queue.submit(Some(encoder.finish()));
        for steps in parts {
            run(&gpu, &mut air, steps);
        }
        let bits = |value: f32| value.to_bits();
        let flow = air.read_flow(&gpu).expect("the device works");
        let force = air.read_forces(&gpu).expect("the device works")[0];
        let flow: Vec<[u32; 4]> = flow
            .iter()
            .map(|(u, p)| [bits(u[0]), bits(u[1]), bits(u[2]), bits(*p)])
            .collect();
        (flow, force)
    };
    for storage in [Storage::Full, Storage::Half] {
        let whole = end(storage, [31, 20]);
        assert!(
            whole == end(storage, [31, 20]),
            "{storage:?}: two runs differ"
        );
        assert!(
            whole.0 == end(storage, [2, 49]).0,
            "{storage:?}: the parts matter"
        );
        assert!(whole.0.iter().flatten().any(|bits| *bits != 0));
    }
}

#[test]
fn wrong_settings_are_errors() {
    let gpu = gpu();
    let fine = endless::<D2>([8; 2], 0.1);
    let still = |_| (D2::vec(|_| 0.0), 0.0);
    let name = |settings| match Air::new(&gpu, settings, 0, still) {
        Err(AirError::Setting { name, .. }) => name,
        Err(other) => panic!("another error: {other}"),
        Ok(_) => "none",
    };
    let mut wrong = vec![("none", fine.clone())];
    for (part, change) in [
        (
            "viscosity",
            (|s| s.viscosity = 0.0) as fn(&mut ferron_fluids::air::AirSettings<D2>),
        ),
        ("viscosity", |s| s.viscosity = 1e-6),
        ("cells", |s| s.cells = [8, 2]),
        ("sides", |s| s.sides[0][1] = Side::Open),
        ("time_step", |s| s.time_step = f32::NAN),
        ("the speed of a side", |s| {
            s.sides[0] = [Side::Wind {
                velocity: D2::vec(|_| 0.4),
                duct: false,
            }; 2];
        }),
        ("the velocity of a wall", |s| {
            s.sides[0] = [Side::Wall {
                velocity: D2::vec(|_| 0.1),
            }; 2];
        }),
    ] {
        let mut settings = fine.clone();
        change(&mut settings);
        wrong.push((part, settings));
    }
    for (part, settings) in wrong {
        assert_eq!(name(settings), part);
    }

    // Some things are fixed when the air is made.
    let mut air = Air::new(&gpu, fine.clone(), 0, still).expect("the settings are fine");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let mut thicker = fine.clone();
    thicker.viscosity = 0.2;
    assert!(air.change(&gpu, &mut encoder, thicker).is_ok());
    let mut other = fine;
    other.storage = Storage::Half;
    assert!(matches!(
        air.change(&gpu, &mut encoder, other),
        Err(AirError::Fixed("storage"))
    ));
}
