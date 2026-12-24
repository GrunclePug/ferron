//! Heat against a plain version and against formulas.

use std::f64::consts::PI;

use ferron_core::glam::Vec2;
use ferron_fields::{
    D2, D3, Dim, FieldError, Heat, HeatEdge, HeatSettings, Map, Shape, Stepping, Substance,
};
use ferron_gpu::GpuContext;

use crate::common::{close, lavapipe, noise, read, sizes, submit, worst};

const ALL: [Stepping; 3] = [Stepping::Simple, Stepping::Legendre, Stepping::Gegenbauer];

/// Something in which heat spreads by one square in one unit of time.
const PLAIN: Substance = Substance::conductor(1.0, 1.0);

fn run<D: Dim>(gpu: &GpuContext, heat: &mut Heat<D>, steps: u32) {
    submit(gpu, |encoder| heat.encode(gpu, encoder, steps));
}

/// How fast every cell warms up, the slow and obvious way.
fn rates<D: Dim>(settings: &HeatSettings<D>, map: &Map<D>, now: &[f64]) -> Vec<f64> {
    let size = sizes(map);
    let h = f64::from(map.spacing());
    let strides = [1, size[0], size[0] * size[1]];
    let of = |cell: usize| settings.substances[usize::from(map.material(cell))];
    (0..now.len())
        .map(|i| {
            let Substance::Conductor {
                conductivity,
                capacity,
                power,
            } = of(i)
            else {
                return 0.0;
            };
            let half = h / 2.0 / f64::from(conductivity);
            let mut sum = f64::from(power) * h;
            for axis in 0..D::AXES {
                let at = i / strides[axis] % size[axis];
                for up in [false, true] {
                    let last = size[axis] - 1;
                    let end = at == if up { last } else { 0 };
                    let edge = settings.edges[axis][usize::from(up)];
                    let other = match (end, up) {
                        (true, true) => i - last * strides[axis],
                        (true, false) => i + last * strides[axis],
                        (false, true) => i + strides[axis],
                        (false, false) => i - strides[axis],
                    };
                    let (temperature, resistance) = if end && edge != HeatEdge::Wrap {
                        match edge {
                            HeatEdge::Held(temperature) => (f64::from(temperature), half),
                            HeatEdge::Cooled {
                                temperature,
                                transfer,
                            } => (f64::from(temperature), half + 1.0 / f64::from(transfer)),
                            _ => continue,
                        }
                    } else {
                        match of(other) {
                            Substance::Conductor { conductivity, .. } => {
                                (now[other], half + h / 2.0 / f64::from(conductivity))
                            }
                            Substance::Held { temperature } => (f64::from(temperature), half),
                            // The surfaces in the test are flat.
                            Substance::Coolant {
                                temperature,
                                transfer,
                            } => (f64::from(temperature), half + 1.0 / f64::from(transfer)),
                        }
                    };
                    sum += (temperature - now[i]) / resistance;
                }
            }
            sum / h / f64::from(capacity)
        })
        .collect()
}

fn matches_the_plain_version<D: Dim>(size: D::PerAxis<u32>, edges: [[HeatEdge; 2]; 3]) {
    let gpu = lavapipe();
    let substances = vec![
        Substance::conductor(1.0, 2.0),
        Substance::conductor(20.0, 3.0).with_power(4.0),
        Substance::Held { temperature: 7.0 },
        Substance::Coolant {
            temperature: -3.0,
            transfer: 5.0,
        },
    ];
    let mut settings = HeatSettings::<D>::new(substances, 1.0);
    settings.edges = D::per_axis(|axis| edges[axis]);
    settings.stepping = Stepping::Simple;
    let mut map = Map::<D>::new(size, 0.5);
    let upper = map.upper();
    // Slabs across the first axis, so that no surface with air has a corner.
    for (material, from, to) in [(1, 0.2, 0.4), (3, 0.5, 0.6), (2, 0.8, 0.9)] {
        map.fill(
            material,
            &Shape::Block {
                lower: D::vec(|a| {
                    if a == 0 {
                        (from * upper[0] * 2.0).round() / 2.0
                    } else {
                        0.0
                    }
                }),
                upper: D::vec(|a| {
                    if a == 0 {
                        (to * upper[0] * 2.0).round() / 2.0
                    } else {
                        upper[a]
                    }
                }),
            },
        );
    }
    let step = settings.longest_simple_step(&map);
    settings.time_step = (0.9 * step) as f32;
    let start: Vec<f32> = noise(4, map.cells().len())
        .iter()
        .map(|x| 10.0 * x)
        .collect();
    let mut heat = Heat::new(&gpu, settings.clone(), map.clone()).expect("valid settings");
    assert_eq!(heat.stages(), 1);
    submit(&gpu, |encoder| {
        heat.encode_values(&gpu, encoder, &start)
            .expect("the size is right");
        heat.encode(&gpu, encoder, 50);
    });
    let mut expected: Vec<f64> = start.iter().copied().map(f64::from).collect();
    for (i, value) in expected.iter_mut().enumerate() {
        match settings.substances[usize::from(map.material(i))] {
            Substance::Held { temperature } | Substance::Coolant { temperature, .. } => {
                *value = f64::from(temperature);
            }
            Substance::Conductor { .. } => {}
        }
    }
    for _ in 0..50 {
        let rates = rates(&settings, &map, &expected);
        for (value, rate) in expected.iter_mut().zip(rates) {
            *value += f64::from(settings.time_step) * rate;
        }
    }
    let (off, most) = worst(&expected, &read(&gpu, heat.values(), 0, start.len()));
    println!("{}D: {off:.1e} of {most:.2}", D::AXES);
    assert!(off < 3e-6 * most);
}

#[test]
fn gpu_and_cpu_agree() {
    use HeatEdge::{Cooled, Held, Insulated, Wrap};
    let cooled = Cooled {
        temperature: 4.0,
        transfer: 0.7,
    };
    matches_the_plain_version::<D2>([70, 20], [[Held(3.0), cooled], [Insulated; 2], [Wrap; 2]]);
    matches_the_plain_version::<D3>([20, 9, 11], [[Wrap; 2], [Insulated, cooled], [Wrap; 2]]);
}

/// How far a pulse of heat is from the formula after it has spread, and how many times the cells
/// were gone through.
fn pulse<D: Dim>(stepping: Stepping, side: u32, steps: u32) -> f64 {
    let gpu = lavapipe();
    let spacing = 20.0 / side as f32;
    let mut settings = HeatSettings::<D>::new(vec![PLAIN], 2.0 / steps as f32);
    settings.stepping = stepping;
    let map = Map::<D>::new(D::per_axis(|_| side), spacing);
    let size = sizes(&map);
    // The heat of 1, a time after it was in one point.
    let formula = |time: f64| -> Vec<f32> {
        (0..map.cells().len())
            .map(|i| {
                let cell = [i % size[0], i / size[0] % size[1], i / size[0] / size[1]];
                let square: f64 = (0..D::AXES)
                    .map(|axis| {
                        let x = (cell[axis] as f64 + 0.5) * f64::from(spacing) - 10.0;
                        x * x
                    })
                    .sum();
                let below = libm::pow(4.0 * PI * time, D::AXES as f64 / 2.0);
                (libm::exp(-square / (4.0 * time)) / below) as f32
            })
            .collect()
    };
    let [start, expected] = [formula(0.5), formula(2.5)];
    let mut heat = Heat::new(&gpu, settings, map).expect("valid settings");
    submit(&gpu, |encoder| {
        heat.encode_values(&gpu, encoder, &start)
            .expect("the size is right");
        heat.encode(&gpu, encoder, steps);
    });
    let got = read(&gpu, heat.values(), 0, start.len());
    let expected: Vec<f64> = expected.into_iter().map(f64::from).collect();
    let (off, most) = worst(&expected, &got);
    println!(
        "{}D {stepping:?}, {side} cells, {steps} steps of {} stages: off by {:.1e}",
        D::AXES,
        heat.stages(),
        off / most
    );
    off / most
}

#[test]
fn pulses_spread_as_the_formula_says() {
    for stepping in ALL {
        // Cells and steps of half the size, a quarter of the error.
        let [coarse, fine] = [1, 2].map(|n| pulse::<D2>(stepping, 50 * n, 10 * n));
        let order = libm::log2(coarse / fine);
        println!("order {order:.2}");
        assert!(coarse < 0.02 && order > 1.6);
        assert!(pulse::<D3>(stepping, 40, 12) < 0.03);
    }
}

#[test]
fn a_wall_of_three_layers_gets_its_known_temperatures() {
    let gpu = lavapipe();
    // Brick, foam and brick between a warm room and the winter, in SI units.
    let room = HeatEdge::Cooled {
        temperature: 20.0,
        transfer: 8.0,
    };
    let winter = HeatEdge::Cooled {
        temperature: -10.0,
        transfer: 25.0,
    };
    for stepping in ALL {
        let substances = vec![Substance::BRICK, Substance::FOAM];
        // Two minutes for a step.
        let mut settings = HeatSettings::<D2>::new(substances, 120.0);
        settings.edges = [[room, winter], [HeatEdge::Wrap; 2]];
        settings.stepping = stepping;
        settings.temperature = 5.0;
        let mut map = Map::<D2>::new([30, 4], 0.01);
        map.fill(
            1,
            &Shape::Block {
                lower: Vec2::new(0.1, 0.0),
                upper: Vec2::new(0.18, 0.04),
            },
        );
        let mut heat = Heat::new(&gpu, settings, map).expect("valid settings");
        // Ten days.
        run(&gpu, &mut heat, 7200);
        let resistance = 1.0 / 8.0 + 0.1 / 0.7 + 0.08 / 0.035 + 0.12 / 0.7 + 1.0 / 25.0;
        let flow = 30.0 / resistance;
        let expected: Vec<f64> = (0..30)
            .map(|i| {
                let x = (f64::from(i) + 0.5) * 0.01;
                let brick = x.min(0.1) + (x - 0.18).max(0.0);
                let foam = (x - 0.1).clamp(0.0, 0.08);
                20.0 - flow * (1.0 / 8.0 + brick / 0.7 + foam / 0.035)
            })
            .collect();
        let got = read(&gpu, heat.values(), 0, 30);
        let (off, _) = worst(&expected, &got);
        println!(
            "{stepping:?}, {} stages: off by {off:.1e} degrees",
            heat.stages()
        );
        assert!(off < 3e-3);
    }
}

#[test]
fn a_heated_plate_gets_as_warm_as_the_formula_says() {
    // A plate that makes heat everywhere and is held at both sides: a parabola.
    let gpu = lavapipe();
    let substances = vec![Substance::ALUMINIUM.with_power(5e7)];
    let mut settings = HeatSettings::<D2>::new(substances, 0.05);
    settings.edges = [[HeatEdge::Held(25.0); 2], [HeatEdge::Insulated; 2]];
    let map = Map::<D2>::new([40, 6], 1e-3);
    let mut heat = Heat::new(&gpu, settings, map).expect("valid settings");
    run(&gpu, &mut heat, 400);
    let got = read(&gpu, heat.values(), 0, 40);
    let expected: Vec<f64> = (0..40)
        .map(|i| {
            let x = (f64::from(i) + 0.5) * 1e-3;
            25.0 + 5e7 / (2.0 * 237.0) * x * (0.04 - x)
        })
        .collect();
    let (off, most) = worst(&expected, &got);
    println!("off by {off:.1e} degrees of {most:.1}");
    // Heat enters the middle of the outermost cells, not all of them, which is off by the same
    // everywhere.
    assert!(off < 5e7 / (8.0 * 237.0) * 1e-6 * 1.05);
    let totals = heat.read_totals(&gpu).expect("read the totals");
    close("power in", totals.input, 5e7 * 0.04 * 0.006, 1e-5);
    close("power out", totals.output, totals.input, 1e-3);
    close("hottest", totals.hottest, most, 1e-3);
}

/// How fast a small and round thing cools in moving air, compared with the formula.
fn cooling<D: Dim>(cells: f32) -> f64 {
    let gpu = lavapipe();
    let air = Substance::Coolant {
        temperature: 20.0,
        transfer: 50.0,
    };
    let mut settings = HeatSettings::<D>::new(vec![air, Substance::ALUMINIUM], 2.0);
    settings.temperature = 100.0;
    let radius = 0.01;
    let spacing = radius / cells;
    let side = 2 * cells as u32 + 6;
    let mut map = Map::<D>::new(D::per_axis(|_| side), spacing);
    map.fill(
        1,
        &Shape::Ball {
            centre: D::vec(|axis| map.upper()[axis] / 2.0),
            radius,
        },
    );
    let volume: usize = (0..map.cells().len())
        .filter(|&i| map.material(i) == 1)
        .count();
    let mut heat = Heat::new(&gpu, settings, map).expect("valid settings");
    let before = heat.read_totals(&gpu).expect("read the totals").heat;
    run(&gpu, &mut heat, 30);
    let after = heat.read_totals(&gpu).expect("read the totals").heat;
    let capacity = 2.42e6 * volume as f64 * libm::pow(f64::from(spacing), D::AXES as f64);
    let [before, after] = [before, after].map(|heat| heat / capacity - 20.0);
    let rate = libm::log(before / after) / 60.0;
    let expected = 50.0 * D::AXES as f64 / (2.42e6 * f64::from(radius));
    println!("{}D: {rate:.5} each second, {expected:.5}", D::AXES);
    rate / expected - 1.0
}

#[test]
fn round_things_cool_as_fast_as_they_should() {
    // Without care for the stairs on their surface, it would be a quarter or a half too fast.
    for off in [cooling::<D2>(9.5), cooling::<D2>(20.0), cooling::<D3>(9.5)] {
        assert!(off.abs() < 0.05, "{off}");
    }
}

#[test]
fn heat_is_never_lost() {
    let gpu = lavapipe();
    for stepping in ALL {
        let substances = vec![PLAIN, Substance::conductor(30.0, 4.0)];
        let mut settings = HeatSettings::<D3>::new(substances, 0.5);
        settings.stepping = stepping;
        let mut map = Map::<D3>::new([20, 18, 16], 0.5);
        map.fill(
            1,
            &Shape::Ball {
                centre: map.upper() / 2.0,
                radius: 3.1,
            },
        );
        let start: Vec<f32> = noise(9, map.cells().len())
            .iter()
            .map(|x| x + 1.0)
            .collect();
        let mut heat = Heat::new(&gpu, settings, map).expect("valid settings");
        submit(&gpu, |encoder| {
            heat.encode_values(&gpu, encoder, &start)
                .expect("the size is right");
        });
        let before = heat.read_totals(&gpu).expect("read the totals").heat;
        run(&gpu, &mut heat, 20);
        let after = heat.read_totals(&gpu).expect("read the totals");
        let off = after.heat / before - 1.0;
        println!("{stepping:?}, {} stages: {off:.1e}", heat.stages());
        assert!(off.abs() < 1e-5);
        // What was uneven has spread.
        assert!(after.hottest < 1.05 * after.heat / (0.125 * (4.0 * 998.0 + 4762.0)));
    }
}

#[test]
fn runs_repeat_and_can_be_split() {
    let gpu = lavapipe();
    let end = |parts: &[u32]| {
        let substances = vec![PLAIN, Substance::conductor(9.0, 2.0).with_power(3.0)];
        let mut map = Map::<D2>::new([50, 40], 1.0);
        map.fill(
            1,
            &Shape::Ball {
                centre: Vec2::new(20.0, 20.0),
                radius: 7.0,
            },
        );
        let mut heat = Heat::new(&gpu, HeatSettings::new(substances, 5.0), map).expect("valid");
        heat.warm(Vec2::new(30.0, 10.0), 5.0, 40.0);
        for steps in parts {
            run(&gpu, &mut heat, *steps);
        }
        read(&gpu, heat.values(), 0, 50 * 40)
    };
    let one = end(&[30]);
    assert!(one.iter().any(|value| *value > 21.0));
    assert!(one == end(&[30]) && one == end(&[1, 20, 9]));
}

#[test]
fn bad_settings_are_refused() {
    let gpu = lavapipe();
    let refuse = |change: fn(&mut HeatSettings<D2>)| {
        let mut settings = HeatSettings::new(vec![PLAIN], 1.0);
        change(&mut settings);
        Heat::new(&gpu, settings, Map::new([32, 32], 1.0)).err()
    };
    assert!(refuse(|_| {}).is_none());
    assert!(matches!(
        refuse(|s| s.edges[0][1] = HeatEdge::Wrap),
        Some(FieldError::Wrap(0))
    ));
    for change in [
        |s: &mut HeatSettings<D2>| s.time_step = 0.0,
        |s: &mut HeatSettings<D2>| s.time_step = 1e9,
        |s: &mut HeatSettings<D2>| s.substances = vec![Substance::conductor(-1.0, 1.0)],
        |s: &mut HeatSettings<D2>| s.temperature = f32::NAN,
    ] {
        assert!(refuse(change).is_some());
    }
}
