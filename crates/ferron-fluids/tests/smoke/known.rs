//! Flows whose answer is known.

use std::f64::consts::PI;

use ferron_fluids::smoke::{Border, Fire, Smoke, SmokeSettings, Transport};
use ferron_fluids::{D2, D3, Dim};

use crate::common::{gpu, run};

/// Eddies that keep their shape, carried once around the box by a wind.
#[test]
fn eddies_keep_their_shape_and_their_energy() {
    let gpu = gpu();
    // How far off the speed is, and the energy that is left.
    let carry = |n: u32, transport: Transport| {
        let mut settings = SmokeSettings::<D2>::new([n; 2], 1.0 / n as f32, 0.5 / n as f32);
        settings.sides = [[Border::Wrap; 2]; 2];
        settings.transport = transport;
        settings.pressure_rounds = 5;
        let k = std::f64::consts::TAU;
        let speed = |x: f64, y: f64| {
            [
                libm::sin(k * x) * libm::cos(k * y),
                -libm::cos(k * x) * libm::sin(k * y),
            ]
        };
        let start = |at: <D2 as Dim>::Vec| {
            let speed = speed(at[0].into(), at[1].into());
            (D2::vec(|axis| 1.0 + speed[axis] as f32), [0.0; 3])
        };
        let mut smoke = Smoke::new(&gpu, settings, 0, start).expect("the settings are fine");
        run(&gpu, &mut smoke, 2 * n);
        let (mut off, mut energy, mut all) = (0.0, 0.0, 0.0);
        for (i, (found, _)) in smoke
            .read_flow(&gpu)
            .expect("the device works")
            .iter()
            .enumerate()
        {
            let at = [i as u32 % n, i as u32 / n].map(|x| (f64::from(x) + 0.5) / f64::from(n));
            // The mean of two faces is a little less than the value between them.
            let mean = libm::cos(0.5 * k / f64::from(n));
            for (axis, right) in speed(at[0], at[1])
                .map(|u| u * mean)
                .into_iter()
                .enumerate()
            {
                let found = f64::from(found[axis]) - 1.0;
                off += (found - right) * (found - right);
                energy += found * found;
                all += right * right;
            }
        }
        ((off / all).sqrt(), energy / all)
    };
    let (simple, left) = carry(64, Transport::Simple);
    println!("Simple, 64 cells: off by {simple:.1e}, energy left {left:.3}");
    let halves = [32, 64, 128].map(|n| carry(n, Transport::Halves));
    let order = libm::log2(halves[0].0 / halves[2].0) / 2.0;
    println!("Halves, 32, 64 and 128 cells: {halves:?}, order {order:.2}");
    assert!(halves[1].0 < 0.1 * simple);
    assert!(halves[1].1 > 0.99);
    assert!(order > 1.8);
}

/// A ring of turning air moves by itself, as fast as Saffman (1970) found for a core that is
/// thickest in the middle: `G / (4 pi R) (ln(8 R / a) - 0.558)`.
#[test]
fn a_vortex_ring_moves_as_fast_as_it_should() {
    let gpu = gpu();
    let (n, radius, core, round) = (64_u32, 11.0, 3.5, 40.0);
    let speed = round / (4.0 * PI * radius) * (libm::log(8.0 * radius / core) - 0.558);
    let mut settings = SmokeSettings::<D3>::new([n; 3], 1.0, 0.5 / speed as f32 * 0.5);
    settings.sides = [[Border::Wrap; 2]; 3];
    settings.pressure_rounds = 3;
    let middle = 32.0;
    // The flow of thin pieces of the ring (Biot and Savart), each as thick as the core.
    let pieces: Vec<[f64; 2]> = (0..64)
        .map(|i| {
            let turn = f64::from(i) / 64.0 * 2.0 * PI;
            [libm::cos(turn), libm::sin(turn)]
        })
        .collect();
    let first = 20.0;
    let start = |at: <D3 as Dim>::Vec| {
        let at = [0, 1, 2].map(|axis| f64::from(at[axis]) - [first, middle, middle][axis]);
        let mut sum = [0.0; 3];
        for [c, s] in &pieces {
            let way = [at[0], at[1] - radius * c, at[2] - radius * s];
            let square: f64 = way.iter().map(|x| x * x).sum();
            let away = square.sqrt().max(1e-9);
            // The share of a round, bell shaped core that is closer than this.
            let x = away / core;
            let inside = libm::erf(x) - 2.0 / PI.sqrt() * x * libm::exp(-x * x);
            let size =
                round / (4.0 * PI) * (2.0 * PI * radius / 64.0) * inside / (away * away * away);
            // The piece points along (0, -s, c).
            sum[0] += size * (-s * way[2] - c * way[1]);
            sum[1] += size * c * way[0];
            sum[2] += size * s * way[0];
        }
        let near = libm::hypot(libm::hypot(at[1], at[2]) - radius, at[0]);
        let smoke = libm::exp(-(near * near) / (core * core)) as f32;
        (D3::vec(|axis| sum[axis] as f32), [smoke, 0.0, 0.0])
    };
    let mut smoke = Smoke::new(&gpu, settings, 0, start).expect("the settings are fine");
    // Where the ring is: the middle of how much the air turns, by the square.
    let place = |smoke: &Smoke<D3>| {
        let flow = smoke.read_flow(&gpu).expect("the device works");
        let n = n as usize;
        let speed = |x: usize, y: usize, z: usize, axis: usize| {
            f64::from(flow[(z % n * n + y % n) * n + x % n].0[axis])
        };
        let (mut sum, mut all) = (0.0, 0.0);
        for z in 1..n - 1 {
            for y in 1..n - 1 {
                for x in 1..n - 1 {
                    let turn = [
                        speed(x, y + 1, z, 2) - speed(x, y - 1, z, 2) - speed(x, y, z + 1, 1)
                            + speed(x, y, z - 1, 1),
                        speed(x, y, z + 1, 0) - speed(x, y, z - 1, 0) - speed(x + 1, y, z, 2)
                            + speed(x - 1, y, z, 2),
                        speed(x + 1, y, z, 1) - speed(x - 1, y, z, 1) - speed(x, y + 1, z, 0)
                            + speed(x, y - 1, z, 0),
                    ];
                    let square: f64 = turn.iter().map(|x| x * x).sum();
                    sum += square * x as f64;
                    all += square;
                }
            }
        }
        sum / all
    };
    let steps = 60;
    let before = place(&smoke);
    run(&gpu, &mut smoke, steps);
    let time = f64::from(steps) * f64::from(smoke.settings().time_step);
    let found = (place(&smoke) - before) / time;
    println!(
        "{found:.3} instead of {speed:.3}: {:.3} of it",
        found / speed
    );
    assert!((found / speed - 1.0).abs() < 0.08);
}

/// Air between a warm and a cold wall goes around. How much more heat it carries than still air
/// is known well (de Vahl Davis 1983).
#[test]
fn warm_air_carries_as_much_heat_as_it_should() {
    let gpu = gpu();
    for (rayleigh, n, wanted) in [(1e4_f32, 32_u32, 2.243), (1e5, 40, 4.519)] {
        let size = 1.0 / n as f32;
        // Heat spreads by 1, so the time in a step is as long as that allows with two rounds.
        let mut settings = SmokeSettings::<D2>::new([n; 2], size, 0.12 * size * size);
        let wall = |heat| Border::Wall { heat, sticky: true };
        settings.sides = [[wall(Some(0.5)), wall(Some(-0.5))], [wall(None); 2]];
        settings.viscosity = 0.71;
        settings.spread = [0.0, 1.0, 0.0];
        settings.gravity = D2::vec(|axis| if axis == 1 { -rayleigh * 0.71 } else { 0.0 });
        settings.pressure_rounds = 2;
        settings.stuff_rounds = 1;
        let start = |at: <D2 as Dim>::Vec| (D2::vec(|_| 0.0), [0.0, 0.5 - at[0], 0.0]);
        let mut smoke = Smoke::new(&gpu, settings, 0, start).expect("the settings are fine");
        run(&gpu, &mut smoke, (0.15 / 0.12 * (n * n) as f32) as u32);
        let stuff = smoke.read_stuff(&gpu).expect("the device works");
        let through = |column: usize, wall: f64| -> f64 {
            let sum: f64 = (0..n as usize)
                .map(|row| f64::from(stuff[row * n as usize + column][1]) - wall)
                .sum();
            // The wall is half a cell away.
            2.0 * sum.abs()
        };
        let (warm, cold) = (through(0, 0.5), through(n as usize - 1, -0.5));
        println!("Rayleigh number {rayleigh:.0e}: {warm:.3} and {cold:.3} (published {wanted})");
        assert!((warm / cold - 1.0).abs() < 0.01);
        assert!((0.5 * (warm + cold) / wanted - 1.0).abs() < 0.03);
    }
}

/// Fuel turns into heat, smoke and burnt air, as long as there is air left.
#[test]
fn fire_turns_fuel_into_heat() {
    let gpu = gpu();
    for (fuel, heat) in [(0.05_f32, 0.5), (0.5, 0.5), (0.05, 0.05)] {
        let mut settings = SmokeSettings::<D3>::new([12; 3], 1.0, 0.1);
        settings.fire = Some(Fire {
            ignition: 0.2,
            speed: 5.0,
            air: 4.0,
            heat: 3.0,
            smoke: 0.4,
        });
        let start = |_| (D3::vec(|_| 0.0), [0.0, heat, fuel]);
        let mut smoke = Smoke::new(&gpu, settings, 0, start).expect("the settings are fine");
        run(&gpu, &mut smoke, 60);
        let [soot, warm, left, burnt] = smoke.read_stuff(&gpu).expect("the device works")[700];
        // Each part of fuel needs 4 of air, and both become burnt air.
        let burns = if heat < 0.16 {
            0.0
        } else {
            fuel.min((1.0 - fuel) / 4.0)
        };
        println!("fuel {fuel}, heat {heat}: {left:.4} left, heat {warm:.4}, burnt {burnt:.4}");
        for (found, wanted) in [
            (left, fuel - burns),
            (warm, heat + 3.0 * burns),
            (soot, 0.4 * burns),
            (burnt, 5.0 * burns),
        ] {
            assert!((found - wanted).abs() < 2e-3, "{found} instead of {wanted}");
        }
    }
}

/// Soot burns where it is hot, and the slower the less fresh air there is.
#[test]
fn hot_soot_burns() {
    let gpu = gpu();
    for (heat, fuel, wanted) in [
        (4.0_f32, 0.0_f32, libm::expf(-3.0)),
        (4.0, 0.5, libm::expf(-1.5)),
        (2.0, 0.0, 1.0),
    ] {
        let mut settings = SmokeSettings::<D3>::new([12; 3], 1.0, 0.1);
        settings.smoke_burns = [3.0, 2.0];
        let start = |_| (D3::vec(|_| 0.0), [0.6, heat, fuel]);
        let mut smoke = Smoke::new(&gpu, settings, 0, start).expect("the settings are fine");
        run(&gpu, &mut smoke, 15);
        let soot = smoke.read_stuff(&gpu).expect("the device works")[700][0];
        println!("heat {heat}, fuel {fuel}: {soot:.4} of 0.6 left");
        assert!((soot / 0.6 - wanted).abs() < 2e-3, "{soot} left");
    }
}

/// A pipe of length 1 with one open end.
fn pipe<D: Dim>(n: u32, transport: Transport) -> SmokeSettings<D> {
    let cells = D::per_axis(|axis| if axis == 0 { n } else { 4 });
    let mut settings = SmokeSettings::<D>::new(cells, 1.0 / n as f32, 0.25 / n as f32);
    let slip = Border::Wall {
        heat: None,
        sticky: false,
    };
    settings.sides = D::per_axis(|axis| [slip, if axis == 0 { Border::Open } else { slip }]);
    settings.thin = true;
    settings.transport = transport;
    settings.pressure_rounds = 8;
    settings
}

/// Gas that burns in the closed end of a pipe takes up as much more room as it gets hotter, and
/// pushes the cold air out. None of its heat may get lost on the way.
fn burning_gas_needs_more_room<D: Dim>(name: &str) {
    let gpu = gpu();
    for (transport, n) in [
        (Transport::Simple, 32),
        (Transport::Corrected, 32),
        (Transport::Halves, 32),
        (Transport::Halves, 64),
    ] {
        let mut settings = pipe::<D>(n, transport);
        settings.fire = Some(Fire {
            ignition: 0.2,
            speed: 4.0,
            air: 5.0,
            heat: 30.0,
            smoke: 0.0,
        });
        // The first 0.3 of the pipe has gas with a heat of 0.5, which burns to 0.5 + 30 * 0.05.
        let start = |at: D::Vec| {
            let gas = f32::from(u8::from(at[0] < 0.296875));
            (D::vec(|_| 0.0), [gas, 0.5 * gas, 0.05 * gas])
        };
        let mut smoke = Smoke::new(&gpu, settings, 0, start).expect("the settings are fine");
        let mass = |smoke: &Smoke<D>| {
            let stuff = smoke.read_stuff(&gpu).expect("the device works");
            let line = &stuff[..n as usize];
            // The mass of the gas, how far it reaches, and how hot it is in the closed end.
            let mass: f64 = line.iter().map(|s| f64::from(s[0] / (1.0 + s[1]))).sum();
            let reach: f64 = line.iter().map(|s| f64::from(s[0])).sum();
            (mass / f64::from(n), reach / f64::from(n), line[2][1])
        };
        let before = mass(&smoke);
        run(&gpu, &mut smoke, 6 * n);
        let after = mass(&smoke);
        let fastest = smoke
            .read_flow(&gpu)
            .expect("the device works")
            .iter()
            .fold(0.0_f32, |most, (speed, _)| most.max(speed[0].abs()));
        println!(
            "{name}, {n} cells, {transport:?}: the gas reaches {:.4} (exact {:.4}), its mass is {:.4} of \
             before, its heat {:.4} (exact 2), and the air still moves at {fastest:.1e}",
            after.1,
            2.0 * before.1,
            after.0 / before.0,
            after.2
        );
        // The front is a few cells wide, which counts for less with smaller ones.
        let most = 1.2 / f64::from(n);
        assert!((after.1 / (2.0 * before.1) - 1.0).abs() < most);
        assert!((after.0 / before.0 - 1.0).abs() < most);
        assert!((after.2 - 2.0).abs() < 0.01);
    }
}

#[test]
fn burning_gas_needs_more_room_2d() {
    burning_gas_needs_more_room::<D2>("2D");
}

#[test]
fn burning_gas_needs_more_room_3d() {
    burning_gas_needs_more_room::<D3>("3D");
}

/// A hot wall warms the air next to it. What the air in the pipe then weighs less has left at the
/// open end.
#[test]
fn warm_air_leaves_the_pipe() {
    let gpu = gpu();
    let n = 64;
    let mut settings = pipe::<D2>(n, Transport::Halves);
    settings.sides[0][0] = Border::Wall {
        heat: Some(2.0),
        sticky: false,
    };
    settings.spread = [0.0, 0.01, 0.0];
    let time_step = settings.time_step;
    let start = |_| (D2::vec(|_| 0.0), [0.0; 3]);
    let mut smoke = Smoke::new(&gpu, settings, 0, start).expect("the settings are fine");
    let missing = |smoke: &Smoke<D2>| -> f64 {
        let stuff = smoke.read_stuff(&gpu).expect("the device works");
        let line = stuff[..n as usize].iter();
        line.map(|s| f64::from(s[1] / (1.0 + s[1])) / f64::from(n))
            .sum()
    };
    // The first moments are very fast.
    run(&gpu, &mut smoke, 60);
    let before = missing(&smoke);
    let mut left = 0.0;
    for _ in 0..60 {
        run(&gpu, &mut smoke, 4);
        let flow = smoke.read_flow(&gpu).expect("the device works");
        left += f64::from(flow[n as usize - 1].0[0] * time_step * 4.0);
    }
    let missing = missing(&smoke) - before;
    println!("the air in the pipe weighs {missing:.4} less, and {left:.4} left it");
    assert!(missing > 0.05);
    assert!((left / missing - 1.0).abs() < 0.03);
}

/// Wind through a pipe with two open ends. The air outside stands still, so the pressure drops by
/// half the square of the speed where it comes in, and that slows down all of the air in the pipe.
/// Drag does the same without open ends.
#[test]
fn wind_through_a_pipe_dies_down() {
    let gpu = gpu();
    let n = 32;
    let start = |_| (D2::vec(|axis| [0.8, 0.0][axis]), [0.0; 3]);
    let speed =
        |smoke: &Smoke<D2>| smoke.read_flow(&gpu).expect("the device works")[n as usize + 9];
    for transport in [Transport::Simple, Transport::Corrected, Transport::Halves] {
        let mut settings = pipe::<D2>(n, transport);
        settings.thin = false;
        settings.sides[0] = [Border::Open; 2];
        let time = 8 * n;
        let mut smoke =
            Smoke::new(&gpu, settings.clone(), 0, start).expect("the settings are fine");
        run(&gpu, &mut smoke, time);
        let found = speed(&smoke).0[0];
        let time = time as f32 * settings.time_step;
        let exact = 0.8 / (1.0 + 0.5 * 0.8 * time);
        println!("{transport:?}, open ends: {found:.4} after a time of {time}, exact {exact:.4}");
        assert!((found / exact - 1.0).abs() < 0.02);

        settings.sides[0] = [Border::Wrap; 2];
        settings.drag = 0.7;
        let mut smoke = Smoke::new(&gpu, settings, 0, start).expect("the settings are fine");
        run(&gpu, &mut smoke, 8 * n);
        let found = speed(&smoke).0[0];
        let exact = 0.8 * libm::expf(-0.7 * time);
        println!("{transport:?}, drag: {found:.5}, exact {exact:.5}");
        assert!((found / exact - 1.0).abs() < 1e-3);
    }
}
