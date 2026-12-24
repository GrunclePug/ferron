//! Walls: plates, a cavity with a lid that moves, and turning cylinders.

use std::f64::consts::PI;

use ferron_fluids::air::{Air, Collision, Motion, Side, Solid, Storage};
use ferron_fluids::{D2, D3, Dim};

use crate::common::{endless, gpu, run};

type V2 = <D2 as Dim>::Vec;

fn wall<D: Dim>(speed: f32) -> Side<D> {
    Side::Wall {
        velocity: D::vec(|axis| if axis == 0 { speed } else { 0.0 }),
    }
}

/// Air that is pushed along between two plates is fastest in the middle, and its speed is a
/// parabola (Poiseuille).
#[test]
fn air_between_plates_moves_like_a_parabola() {
    let gpu = gpu();
    for collision in [Collision::TwoRates, Collision::Cumulants] {
        let (cells, viscosity, push) = (16, 0.1, 1e-5);
        let mut settings = endless::<D2>([4, cells], viscosity);
        settings.collision = collision;
        settings.push = D2::vec(|axis| if axis == 0 { push } else { 0.0 });
        settings.sides[1] = [wall(0.0); 2];
        let mut air = Air::new(&gpu, settings, 0, |_| (D2::vec(|_| 0.0), 0.0))
            .expect("the settings are fine");
        run(&gpu, &mut air, 12_000);
        let high = f64::from(cells);
        let most = f64::from(push) * high * high / 8.0 / f64::from(viscosity);
        let off = air
            .read_flow(&gpu)
            .expect("the device works")
            .iter()
            .enumerate()
            .map(|(cell, (velocity, _))| {
                let y = (f64::from(cell as u32 / 4) + 0.5) / high;
                (f64::from(velocity[0]) / most - 4.0 * y * (1.0 - y)).abs()
            })
            .fold(0.0, f64::max);
        println!("{collision:?}: off by {off:.1e} of the fastest speed");
        // Two rates put the wall exactly between the cells. The others are a little off, by less
        // the more cells there are.
        assert!(
            off < if collision == Collision::TwoRates {
                2e-5
            } else {
                2e-3
            }
        );
    }
}

/// Speed across the middle of a square box whose lid moves, for a Reynolds number of 100 and
/// 1000 (Ghia, Ghia and Shin 1982, table 1).
const GHIA: [[f64; 3]; 15] = [
    [0.9766, 0.84123, 0.65928],
    [0.9688, 0.78871, 0.57492],
    [0.9609, 0.73722, 0.51117],
    [0.9531, 0.68717, 0.46604],
    [0.8516, 0.23151, 0.33304],
    [0.7344, 0.00332, 0.18719],
    [0.6172, -0.13641, 0.05702],
    [0.5000, -0.20581, -0.06080],
    [0.4531, -0.21090, -0.10648],
    [0.2813, -0.15662, -0.27805],
    [0.1719, -0.10150, -0.38289],
    [0.1016, -0.06434, -0.29730],
    [0.0703, -0.04775, -0.22220],
    [0.0625, -0.04192, -0.20196],
    [0.0547, -0.03717, -0.18109],
];

fn cavity(reynolds: f64, column: usize, steps: u32, storage: Storage) -> f64 {
    let gpu = gpu();
    let (cells, lid) = (64, 0.1);
    let mut settings = endless::<D2>([cells; 2], lid * cells as f32 / reynolds as f32);
    settings.storage = storage;
    settings.sides = [[wall(0.0); 2], [wall(0.0), wall(lid)]];
    let mut air =
        Air::new(&gpu, settings, 0, |_| (D2::vec(|_| 0.0), 0.0)).expect("the settings are fine");
    run(&gpu, &mut air, steps);
    let flow = air.read_flow(&gpu).expect("the device works");
    let at = |row: u32| {
        let cell = (row * cells + cells / 2) as usize;
        f64::from(flow[cell - 1].0[0] + flow[cell].0[0]) / 2.0 / f64::from(lid)
    };
    GHIA.iter()
        .map(|row| {
            let place = row[0] * f64::from(cells) - 0.5;
            let low = (place as u32).min(cells - 2);
            let part = place - f64::from(low);
            (at(low) * (1.0 - part) + at(low + 1) * part - row[column]).abs()
        })
        .fold(0.0, f64::max)
}

#[test]
fn a_moving_lid_turns_the_air_below() {
    let off = cavity(100.0, 1, 16_000, Storage::Full);
    println!("Reynolds number 100: off by {off:.4} of the speed of the lid");
    // The table itself is about as far from newer results.
    assert!(off < 0.007);
}

#[test]
fn a_moving_lid_turns_thinner_air_below() {
    let off = cavity(1000.0, 2, 40_000, Storage::Half);
    println!("Reynolds number 1000, half the bits: off by {off:.4} of the speed of the lid");
    // 0.012 with 128 cells and 0.006 with 256, see `make air-bench`.
    assert!(off < 0.035);
}

/// Between a cylinder that turns and one around it, the speed is `a r + b / r` (Couette), and
/// the torque on both is the same.
#[test]
fn a_turning_cylinder_takes_the_air_along() {
    let gpu = gpu();
    let mut errors = Vec::new();
    for scale in [1, 2] {
        let cells = 32 * scale;
        let (inner, outer) = (5.2 * f64::from(scale), 14.7 * f64::from(scale));
        let (viscosity, spin) = (0.1, 0.05 / f64::from(scale) / inner);
        // The middle is not the middle of a cell.
        let centre: V2 = D2::vec(|axis| [0.5 * cells as f32 + 0.2, 0.5 * cells as f32 - 0.1][axis]);
        let settings = endless::<D2>([cells; 2], viscosity);
        let mut air = Air::new(&gpu, settings, 2, |_| (D2::vec(|_| 0.0), 0.0))
            .expect("the settings are fine");
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let away = |at: V2| libm::hypot(f64::from(at[0] - centre[0]), f64::from(at[1] - centre[1]));
        air.set_solids(&gpu, &mut encoder, |at| {
            let away = away(at);
            if away < 0.5 * (inner + outer) {
                Solid {
                    distance: (away - inner) as f32,
                    body: 0,
                }
            } else {
                Solid {
                    distance: (outer - away) as f32,
                    body: 1,
                }
            }
        });
        let motion = |spin: f64| Motion {
            velocity: D2::vec(|_| 0.0),
            centre,
            spin: [0.0, 0.0, spin as f32],
        };
        air.set_motions(&gpu, &mut encoder, &[motion(spin), motion(0.0)]);
        gpu.queue.submit(Some(encoder.finish()));
        run(&gpu, &mut air, 5_000 * scale * scale);

        let a = -spin * inner * inner / (outer * outer - inner * inner);
        let b = -a * outer * outer;
        let mut off = 0.0_f64;
        for (cell, (velocity, _)) in air
            .read_flow(&gpu)
            .expect("the device works")
            .iter()
            .enumerate()
        {
            let at = [cell as u32 % cells, cell as u32 / cells].map(|i| i as f32 + 0.5);
            let at: V2 = at.into();
            let away = away(at);
            if away > inner && away < outer {
                let speed = a * away + b / away;
                let right = [
                    -f64::from(at[1] - centre[1]) / away * speed,
                    f64::from(at[0] - centre[0]) / away * speed,
                ];
                for axis in 0..2 {
                    off = off.max((f64::from(velocity[axis]) - right[axis]).abs());
                }
            }
        }
        let off = off / (spin * inner);
        let torque = 4.0 * PI * f64::from(viscosity) * b;
        let forces = air.read_forces(&gpu).expect("the device works");
        let wrong = [
            (forces[0].torque[2] / -torque - 1.0).abs(),
            (forces[1].torque[2] / torque - 1.0).abs(),
        ];
        println!(
            "{cells} cells: speed off by {off:.1e}, torque by {:.1e} and {:.1e}",
            wrong[0], wrong[1]
        );
        errors.push((off, wrong[0].max(wrong[1])));
    }
    assert!(errors[1].0 < 2e-2 && errors[1].0 < 0.4 * errors[0].0);
    assert!(errors[1].1 < 4e-3);
}

/// In a box that is closed all around in 3D, a push from below only makes pressure.
#[test]
fn air_at_rest_stays_at_rest_and_gets_heavier_below() {
    let gpu = gpu();
    let mut settings = endless::<D3>([10, 12, 9], 0.05);
    settings.sides = [[wall(0.0); 2], [wall(0.0); 2], [wall(0.0), Side::Slip]];
    settings.push = D3::vec(|axis| [0.0, -1e-4, 0.0][axis]);
    let weight = |at: <D3 as Dim>::Vec| -1e-4 * (at[1] - 6.0);
    let mut air = Air::new(&gpu, settings, 0, |at| (D3::vec(|_| 0.0), weight(at)))
        .expect("the settings are fine");
    run(&gpu, &mut air, 3000);
    let flow = air.read_flow(&gpu).expect("the device works");
    let fastest = flow
        .iter()
        .flat_map(|(u, _)| [0, 1, 2].map(|axis| u[axis].abs()))
        .fold(0.0, f32::max);
    let below: f32 = flow[..10].iter().map(|cell| cell.1).sum::<f32>() / 10.0;
    let above: f32 = flow[110..120].iter().map(|cell| cell.1).sum::<f32>() / 10.0;
    println!("fastest {fastest:.1e}, pressure {below:.3e} below, {above:.3e} above");
    assert!(fastest < 1e-6);
    assert!((below - above - 11.0e-4).abs() < 3e-6);
}
