//! Cloth in the wind.

#![cfg(feature = "cloth")]

use ferron_core::{D2, D3, Dim};
use ferron_coupling::{SailError, Sails};
use ferron_fluids::air::{Air, AirSettings, Side};
use ferron_gpu::{GpuContext, read_buffer};
use ferron_grid::GridSettings;
use ferron_particles::{Particles, Springs, Start};

const CELL: f32 = 0.02;
const TIME_STEP: f32 = 1e-3;
const DENSITY: f32 = 1.2;

fn device() -> GpuContext {
    let hardware = std::env::var_os("FERRON_HARDWARE").is_some();
    GpuContext::new_headless(!hardware).expect("there is such a device")
}

/// Air with a viscosity of `thick` cells^2 in a step.
fn air<D: Dim>(cells: [u32; 3], thick: f32) -> AirSettings<D> {
    let viscosity = thick * CELL * CELL / TIME_STEP;
    let cells = D::per_axis(|axis| cells[axis]);
    let mut settings = AirSettings::<D>::new(cells, CELL, TIME_STEP, viscosity);
    settings.density = DENSITY;
    settings.outside_push = true;
    settings
}

/// Springs in the same box.
fn springs<D: Dim>(cells: [u32; 3], wrap: bool) -> Springs<D> {
    Springs {
        grid: GridSettings {
            lower: D::vec(|_| 0.0),
            size: D::vec(|axis| cells[axis] as f32 * CELL),
            wrap: D::per_axis(|_| wrap),
            radius: 0.5 * CELL,
        },
        stiffness: 1.0,
        contact: 0.0,
        damping: 0.0,
        stretch: f32::INFINITY,
        gravity: D::vec(|_| 0.0),
        half_life: f32::INFINITY,
        pull: None,
        time_step: TIME_STEP,
    }
}

/// A sheet of particles, or a line in 2D, at right angles to the first axis. The rows are half a
/// cell apart, and there are `rows` of them from `lower` on.
fn sheet<D: Dim>(at: f32, lower: f32, rows: u32, mass: f32) -> Start<D> {
    let mut start = Start::default();
    for z in 0..if D::AXES == 3 { rows } else { 1 } {
        for y in 0..rows {
            let place = [at, y as f32, z as f32];
            start.positions.push(D::vec(|axis| match axis {
                0 => at,
                _ => lower + (place[axis] + 0.5) * 0.5 * CELL,
            }));
            start.velocities.push(D::vec(|_| 0.0));
            start.species.push(0);
            start.masses.push(mass);
        }
    }
    start
}

/// The momentum of the air and that of the cloth.
fn momentum<D: Dim>(
    gpu: &GpuContext,
    air: &Air<D>,
    cloth: &Particles<Springs<D>>,
    masses: &[f32],
) -> [Vec<f64>; 2] {
    let cell = (0..D::AXES).fold(f64::from(DENSITY), |all, _| all * f64::from(CELL));
    let square = f64::from(CELL / TIME_STEP) * f64::from(CELL / TIME_STEP) / 3.0;
    let mut sums = [vec![0.0; D::AXES], vec![0.0; D::AXES]];
    let pushes: Vec<D::Vec> = read_buffer(
        gpu,
        air.outside_push().expect("it is on"),
        (0..D::AXES)
            .map(|axis| air.settings().cells[axis] as usize)
            .product(),
    )
    .expect("the device works");
    let flow = air.read_flow(gpu).expect("the device works");
    for ((velocity, pressure), push) in flow.iter().zip(&pushes) {
        let dense = f64::from(DENSITY) + f64::from(*pressure) / square;
        for axis in 0..D::AXES {
            // What `read_flow` says is after half of the push in the next step.
            let half = 0.5 * f64::from(push[axis] * TIME_STEP) / dense;
            sums[0][axis] += (f64::from(velocity[axis]) - half) * dense / f64::from(DENSITY) * cell;
        }
    }
    let count = cloth.count() as usize;
    let speeds: Vec<D::Vec> =
        read_buffer(gpu, cloth.velocities(), count).expect("the device works");
    let labels: Vec<u32> = read_buffer(gpu, cloth.labels(), count).expect("the device works");
    for (speed, label) in speeds.iter().zip(&labels) {
        for axis in 0..D::AXES {
            sums[1][axis] += f64::from(speed[axis] * masses[(label >> 8) as usize]);
        }
    }
    sums
}

/// A piece of cloth is thrown into still air.
fn thrown<D: Dim>(cells: u32, ratio: f32) {
    let gpu = device();
    let mut air = Air::<D>::new(&gpu, air([cells; 3], 0.02), 0, |_| (D::vec(|_| 0.0), 0.0))
        .expect("valid settings");
    // By the mass of air in a layer of one cell.
    let area = if D::AXES == 2 { 0.5 } else { 0.25 };
    let mass = ratio * area * (0..D::AXES).fold(DENSITY, |all, _| all * CELL);
    let middle = cells as f32 * CELL / 2.0;
    let rows = cells;
    let mut start = sheet::<D>(middle, middle / 2.0, rows, mass);
    for (velocity, place) in start.velocities.iter_mut().zip(&start.positions) {
        velocity[0] = 1.0;
        velocity[1] = 0.5 * (place[1] / middle - 1.0);
    }
    let stiffness = 0.02 * mass / TIME_STEP / TIME_STEP;
    let rules = springs([cells; 3], true);
    let start = start.tied(&rules.grid, 0.55 * CELL, stiffness);
    let mut cloth = Particles::new(&gpu, rules, &start).expect("the cloth is fine");
    let mut sails = Sails::new(&gpu, &cloth, &start.masses, &air).expect("they fit");
    let before = momentum(&gpu, &air, &cloth, &start.masses);
    let mut speeds = vec![];
    let mut off = 0.0_f64;
    for _ in 0..5 {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        sails
            .encode(&gpu, &mut encoder, &mut cloth, &mut air, 20)
            .expect("they fit");
        gpu.queue.submit(Some(encoder.finish()));
        let after = momentum(&gpu, &air, &cloth, &start.masses);
        for axis in 0..D::AXES {
            let change = after[0][axis] + after[1][axis] - before[0][axis] - before[1][axis];
            off = off.max(change.abs() / before[1][0]);
        }
        speeds.push(after[1][0] / before[1][0]);
    }
    println!(
        "{}D, {ratio} of the mass of the air in a layer of cells: {:?} of the momentum left, off \
         by {off:.1e}",
        D::AXES,
        speeds
            .iter()
            .map(|s| (s * 1e4).round() / 1e4)
            .collect::<Vec<_>>()
    );
    assert!(off < 1e-6);
    // The rest goes up and down with the sound that the start made.
    assert!(speeds.iter().all(|left| (0.0..0.8).contains(left)));
}

#[test]
fn thrown_cloth_loses_what_the_air_gets() {
    std::thread::scope(|scope| {
        for ratio in [0.01, 1.0, 30.0] {
            scope.spawn(move || thrown::<D2>(48, ratio));
            scope.spawn(move || thrown::<D3>(20, ratio));
        }
    });
}

/// How much air flows through a duct with a net across it, or without.
fn through<D: Dim>(net: Option<f32>) -> f32 {
    let gpu = device();
    let cells = [32, 16, 16];
    let mut settings = air::<D>(cells, 0.1);
    settings.sides = D::per_axis(|axis| {
        let still = Side::Wall {
            velocity: D::vec(|_| 0.0),
        };
        [if axis == 0 { Side::Wrap } else { still }; 2]
    });
    settings.push = D::vec(|axis| if axis == 0 { 0.5 } else { 0.0 });
    let mut air = Air::new(&gpu, settings, 0, |_| (D::vec(|_| 0.0), 0.0)).expect("valid settings");
    let mut rules = springs::<D>(cells, false);
    // Everything stays where it is.
    let start = sheet::<D>(0.313, 0.0, 32, f32::INFINITY);
    rules.grid.wrap = D::per_axis(|axis| axis == 0);
    let mut cloth = Particles::new(&gpu, rules, &start).expect("the cloth is fine");
    let mut sails = Sails::new(&gpu, &cloth, &start.masses, &air).expect("they fit");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    match net {
        Some(_) => sails
            .encode(&gpu, &mut encoder, &mut cloth, &mut air, 400)
            .expect("they fit"),
        None => air.encode(&mut encoder, 400),
    }
    gpu.queue.submit(Some(encoder.finish()));
    let flow = air.read_flow(&gpu).expect("the device works");
    flow.iter().map(|(velocity, _)| velocity[0]).sum::<f32>() / flow.len() as f32
}

#[test]
fn air_does_not_go_through_cloth() {
    std::thread::scope(|scope| {
        for check in [through::<D2> as fn(_) -> _, through::<D3>] {
            scope.spawn(move || {
                let [open, closed] = [None, Some(0.0)].map(check);
                println!("{open:.4} m/s without cloth, {closed:.6} with it");
                assert!(closed.abs() < 0.01 * open);
            });
        }
    });
}

/// A sheet that starts to move along itself takes air with it, as Stokes worked out: the momentum
/// grows with the root of time. As cloth is spread over the cells around it, the air in there
/// moves along from the start.
#[test]
fn a_sheet_drags_the_air_along_as_stokes_says() {
    let gpu = device();
    let cells = [128, 8, 1];
    for (at, thick) in [(1.283, 0.05), (1.28, 0.05), (1.29, 0.2)] {
        let mut air = Air::<D2>::new(&gpu, air(cells, thick), 0, |_| ([0.0; 2].into(), 0.0))
            .expect("valid settings");
        let mut start = sheet::<D2>(at, 0.0, 16, f32::INFINITY);
        let speed = 0.5;
        for velocity in &mut start.velocities {
            velocity.y = speed;
        }
        let rules = springs::<D2>(cells, true);
        let mut cloth = Particles::new(&gpu, rules, &start).expect("the cloth is fine");
        let mut sails = Sails::new(&gpu, &cloth, &start.masses, &air).expect("they fit");
        let viscosity = f64::from(air.settings().viscosity);
        let mut layers = vec![];
        for round in 1..=4_u32 {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            sails
                .encode(&gpu, &mut encoder, &mut cloth, &mut air, 400)
                .expect("they fit");
            gpu.queue.submit(Some(encoder.finish()));
            let [got, _] = momentum(&gpu, &air, &cloth, &[0.0; 16]);
            // As how many layers of cells that move along with the sheet.
            let layer = f64::from(DENSITY * speed * CELL * CELL) * 8.0;
            let time = f64::from(round) * 400.0 * f64::from(TIME_STEP);
            let right = 4.0 * libm::sqrt(viscosity * time / std::f64::consts::PI);
            layers.push(got[1] / layer - right / f64::from(CELL));
            assert!(got[0].abs() < 1e-3 * got[1]);
        }
        println!("at {at} with {thick}: {layers:.3?} layers more than Stokes says");
        assert!(layers.iter().all(|more| (0.9..1.7).contains(more)));
        assert!((layers[3] - layers[0]).abs() < 0.1);
    }
}

#[test]
fn what_does_not_fit_is_an_error() {
    let gpu = device();
    let cells = [16; 3];
    let start = sheet::<D2>(0.1, 0.05, 8, 1.0);
    let cloth = Particles::new(&gpu, springs(cells, true), &start).expect("the cloth is fine");
    let mut settings = air::<D2>(cells, 0.1);
    let still = |_| ([0.0; 2].into(), 0.0);
    let mut fine = Air::new(&gpu, settings.clone(), 0, still).expect("valid settings");
    settings.outside_push = false;
    let deaf = Air::new(&gpu, settings, 0, still).expect("valid settings");
    let result = Sails::new(&gpu, &cloth, &start.masses, &deaf);
    assert!(matches!(result, Err(SailError::NoPush)));
    let result = Sails::new(&gpu, &cloth, &start.masses[1..], &fine);
    assert!(matches!(
        result,
        Err(SailError::Masses {
            masses: 7,
            particles: 8
        })
    ));
    let mut sails = Sails::new(&gpu, &cloth, &[], &fine).expect("they fit");
    let mut rules = springs(cells, true);
    rules.time_step *= 0.7;
    let mut cloth = Particles::new(&gpu, rules, &start).expect("the cloth is fine");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let result = sails.encode(&gpu, &mut encoder, &mut cloth, &mut fine, 1);
    assert!(matches!(result, Err(SailError::TimeStep { .. })));
}
