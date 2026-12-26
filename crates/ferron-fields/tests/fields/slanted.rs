//! Matter with a direction, and matter with a negative index, against formulas.

use std::f64::consts::{PI, TAU};

use ferron_core::glam::{Vec2, Vec3};
use ferron_fields::{
    Beam, Cloak, D2, D3, Dim, Edge, Envelope, Grain, Map, Matter, Maxwell, MaxwellSettings,
    MaxwellSource, Polarisation, Pole, Rich, Shape, Signal, Slant, Stencil, known,
};
use ferron_gpu::GpuContext;

use crate::common::{close, lavapipe, noise, read, submit, tone};
use crate::maxwell::{cavity, plane, run};

const WIDE: Stencil = Stencil::Wide { shortest: 8.0 };

#[test]
fn closed_boxes_with_slanted_matter_keep_the_energy() {
    let gpu = lavapipe();
    let slants = |scale: f32| {
        vec![
            Slant {
                strengths: [0.3 * scale, 0.0, 0.1],
                frequency: 0.0,
                friction: 0.0,
            },
            Slant {
                strengths: [0.0, 1.5, 0.4 * scale],
                frequency: 0.12,
                friction: 0.0,
            },
        ]
    };
    let turned = Rich {
        grain: Grain::Around {
            centre: Vec3::new(9.0, 8.5, 0.0),
            axis: Vec3::new(0.2, 0.1, 1.0),
        },
        electric: slants(1.0),
        permeable: slants(0.5),
        ..Rich::glass(1.2)
    };
    let magnetic = Rich {
        magnetic: vec![Pole::Drude {
            plasma: 0.06,
            friction: 0.0,
        }],
        ..Rich::glass(1.0)
    };
    let matter = vec![Matter::empty(), turned.into(), magnetic.into()];
    let settings = cavity::<D3>(matter, WIDE, 0.95);
    let mut map = Map::<D3>::new([18, 17, 16], 1.0);
    for (material, x, radius) in [(1, 9.0, 6.3), (2, 3.0, 2.2)] {
        let centre = Vec3::splat(x);
        map.fill(material, &Shape::Ball { centre, radius });
    }
    let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
    submit(&gpu, |encoder| {
        maxwell
            .encode_values(&gpu, encoder, &noise(5, 18 * 17 * 16 * 6))
            .expect("the size is right");
    });
    run(&gpu, &mut maxwell, 1);
    let all = |maxwell: &Maxwell<D3>| maxwell.energy(&gpu).expect("read");
    let before: f64 = all(&maxwell).iter().sum();
    for steps in [10, 100, 1000] {
        run(&gpu, &mut maxwell, steps);
        let [fields, poles] = all(&maxwell);
        let off = (fields + poles) / before - 1.0;
        println!(
            "{steps} steps more: off by {off:.1e}, {:.0}% in poles",
            100.0 * poles / before
        );
        assert!(off.abs() < 1e-5 && poles > 0.05 * before);
    }
}

/// What matter with a direction has along its axes for radians in each unit of time.
fn along_axes(slants: &[Slant], turn: f64) -> [f64; 3] {
    let mut all = [1.0; 3];
    for slant in slants {
        let own = TAU * f64::from(slant.frequency);
        for (value, strength) in all.iter_mut().zip(slant.strengths) {
            let strength = f64::from(strength);
            *value += if own == 0.0 {
                -strength / (turn * turn)
            } else {
                strength / (1.0 - turn * turn / (own * own))
            };
        }
    }
    all
}

/// By what part a wave in a crystal turns faster than it should, with some cells for each wave. The
/// second axis of the crystal is `angle` off the way of the wave, in the plane of the field.
fn crystal_wave<D: Dim>(long: u32, stencil: Stencil, angle: f64) -> f64 {
    let gpu = lavapipe();
    let frequency = 1.0 / (1.6 * f64::from(long));
    let (sin, cos) = libm::sincos(angle);
    // The third axis is out of the plane of the wave and its field.
    let grain = Grain::Along {
        first: Vec3::new(-sin as f32, cos as f32, 0.0),
        third: Vec3::Z,
    };
    let tensor = [2.0, 3.0, 2.5];
    let matter = Rich::tensor(grain, tensor, [1.0; 3], frequency);
    let slants = matter.electric.clone();
    let mut settings = MaxwellSettings::<D>::new(vec![matter.into()], 1.0);
    settings.edges = D::per_axis(|_| [Edge::Wrap; 2]);
    settings.polarisation = Polarisation::Within;
    settings.stencil = stencil;
    // As many steps for each turn on all grids.
    settings.time_step = long as f32 / 100.0;
    let step = f64::from(settings.time_step);
    let map = Map::<D>::new(D::per_axis(|axis| if axis == 0 { long } else { 4 }), 1.0);
    let wave = TAU / f64::from(long);
    let (start, _) = plane(
        &settings,
        &map,
        [wave, 0.0, 0.0],
        1.6,
        [0.0, 1.0, 0.0],
        |_| 1.0,
    );
    let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
    submit(&gpu, |encoder| {
        maxwell
            .encode_values(&gpu, encoder, &start)
            .expect("the size is right");
    });
    // The displacement is across the wave, so that part of the inverse counts.
    let speed = |turn: f64| {
        let [one, two, _] = along_axes(&slants, turn);
        libm::sqrt(cos * cos / one + sin * sin / two)
    };
    let mut turn = wave * speed(TAU * frequency);
    for _ in 0..50 {
        turn = wave * speed(turn);
    }
    // One cell in the middle, over 40 turns.
    let samples = libm::round(40.0 * TAU / turn / step) as u32;
    maxwell.set_antennas(&gpu, &[D::vec(|_| 2.0)], 1, samples);
    run(&gpu, &mut maxwell, samples);
    let heard = read(&gpu, maxwell.heard(), 0, samples as usize);
    // A window that falls to both sides keeps other waves out.
    let heard: Vec<f64> = heard
        .iter()
        .enumerate()
        .map(|(i, x)| x * (1.0 - libm::cos(TAU * (i as f64 + 0.5) / f64::from(samples))))
        .collect();
    let strength = |turn: f64| tone(&heard, turn * step / TAU).0;
    let (mut low, mut high) = (0.97 * turn, 1.03 * turn);
    for _ in 0..40 {
        let [a, b] = [(2.0 * low + high) / 3.0, (low + 2.0 * high) / 3.0];
        if strength(a) < strength(b) {
            low = a;
        } else {
            high = b;
        }
    }
    (low + high) / 2.0 / turn - 1.0
}

#[test]
fn light_in_a_crystal_goes_as_fast_as_it_should() {
    for angle in [0.0, 0.5, 1.1] {
        let off = [16, 32].map(|long| crystal_wave::<D2>(long, WIDE, angle));
        println!(
            "axis off by {angle}: {:.2e} with 16 cells, {:.2e} with 32",
            off[0], off[1]
        );
        assert!(off[0].abs() < 0.02 && off[1].abs() < 0.005);
        // Half the cells make a quarter of the error.
        let order = libm::log2(off[0] / off[1]);
        assert!((1.7..2.4).contains(&order), "{order}");
    }
    let off = crystal_wave::<D3>(32, WIDE, 0.5);
    println!("in 3D: {off:.2e}");
    assert!(off.abs() < 0.005);
}

/// How strong the field is on each edge, from two moments a quarter of a turn apart.
fn strengths(
    gpu: &GpuContext,
    maxwell: &mut Maxwell<D2>,
    part: usize,
    quarter: u32,
) -> Vec<[f64; 2]> {
    let cells = maxwell.map().cells().len();
    let one = read(gpu, maxwell.values(), part * cells, cells);
    run(gpu, maxwell, quarter);
    let two = read(gpu, maxwell.values(), part * cells, cells);
    one.into_iter().zip(two).map(|(a, b)| [a, b]).collect()
}

fn beam_at(at: Vec2, width: f32, long: f32, rise: f32, electric: Vec3) -> MaxwellSource<D2> {
    MaxwellSource::Beam {
        beam: Beam {
            at,
            towards: Vec2::X,
            width,
            focus: None,
            amplitude: 1.0,
            signal: Signal {
                envelope: Envelope::Steady { rise },
                ..Signal::tone(1.0 / long)
            },
        },
        electric,
    }
}

#[test]
fn a_crystal_leads_light_aside() {
    // Light falls straight on a crystal, and still goes on at an angle in it.
    let gpu = lavapipe();
    let (long, quarter) = (24.0_f32, 16);
    let [first, second] = [1.7_f64, 2.6];
    let angle = 0.7_f64;
    let deep = 160.0;
    let centre = |there: bool| {
        let grain = Grain::Along {
            first: Vec3::new(libm::cos(angle) as f32, libm::sin(angle) as f32, 0.0),
            third: Vec3::Z,
        };
        let crystal = Rich::tensor(
            grain,
            [first, second, second],
            [1.0; 3],
            1.0 / f64::from(long),
        );
        let mut settings = MaxwellSettings::<D2>::new(vec![Matter::empty(), crystal.into()], 1.0);
        settings.polarisation = Polarisation::Within;
        settings.stencil = WIDE;
        settings.time_step = long / 64.0;
        let mut map = Map::<D2>::new([260, 260], 1.0);
        if there {
            let block = Shape::Block {
                lower: Vec2::new(50.0, -9.0),
                upper: Vec2::new(50.0 + deep, 300.0),
            };
            map.fill(1, &block);
        }
        let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
        let source = beam_at(Vec2::new(25.0, 130.0), 40.0, long, 4.0 * long, Vec3::Y);
        maxwell.set_sources(&gpu, &[source]);
        run(&gpu, &mut maxwell, 64 * 40);
        // The part of the field across the way of the light, on a line behind the crystal.
        let field = strengths(&gpu, &mut maxwell, 2, quarter);
        let (mut all, mut sum) = (0.0, 0.0);
        for y in 15..245 {
            let [a, b] = field[y * 260 + 225];
            all += a * a + b * b;
            sum += (a * a + b * b) * (y as f64 + 0.5);
        }
        sum / all
    };
    let shift = centre(true) - centre(false);
    let (sin, cos) = libm::sincos(angle);
    let inverse = sin * sin / first + cos * cos / second;
    let expected = (1.0 / first - 1.0 / second) * sin * cos / inverse * f64::from(deep);
    // The sign says to which side of the first axis it goes.
    println!(
        "aside by {:.2} degrees",
        libm::atan(expected / f64::from(deep)).to_degrees()
    );
    close("aside", shift.abs(), expected, 0.05);
}

#[test]
fn waves_run_backwards_in_a_slab_with_a_negative_index() {
    let gpu = lavapipe();
    let (long, period) = (40.0_f32, 100_u32);
    let frequency = 1.0 / long;
    let drude = || {
        vec![Pole::Drude {
            plasma: frequency * 2.0_f32.sqrt(),
            friction: 0.0,
        }]
    };
    let plain = Rich {
        poles: drude(),
        magnetic: drude(),
        ..Rich::glass(1.0)
    };
    let grain = Grain::Along {
        first: Vec3::new(0.6, 0.8, 0.0),
        third: Vec3::Z,
    };
    let slanted = Rich::tensor(grain, [-1.0; 3], [-1.0; 3], f64::from(frequency));
    let deep = 50.0;
    for (name, matter, limit) in [("poles", plain, 0.02), ("slanted poles", slanted, 0.06)] {
        let heard = [true, false].map(|there| {
            let matter = vec![Matter::empty(), matter.clone().into()];
            let mut settings = MaxwellSettings::<D2>::new(matter, 1.0);
            settings.edges[1] = [Edge::Wrap; 2];
            settings.stencil = WIDE;
            settings.time_step = long / period as f32;
            let mut map = Map::<D2>::new([260, 4], 1.0);
            if there {
                let block = Shape::Block {
                    lower: Vec2::new(100.0, -9.0),
                    upper: Vec2::new(100.0 + deep, 9.0),
                };
                map.fill(1, &block);
            }
            let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
            let at = Vec2::new(30.0, 2.0);
            let source = beam_at(at, f32::INFINITY, long, 8.0 * long, Vec3::Z);
            maxwell.set_sources(&gpu, &[source]);
            let places = [60.0, 115.0, 125.0, 220.0].map(|x| Vec2::new(x, 2.0));
            maxwell.set_antennas(&gpu, &places, 2, period);
            run(&gpu, &mut maxwell, 60 * period);
            let heard = read(&gpu, maxwell.heard(), 0, 4 * period as usize);
            [0, 1, 2, 3].map(|i| {
                let one: Vec<f64> = heard.iter().skip(i).step_by(4).copied().collect();
                tone(&one, 1.0 / f64::from(period))
            })
        });
        let [with, without] = heard;
        let turns = |a: f64, b: f64| (a - b + PI).rem_euclid(TAU) - PI;
        // It is ahead by twice the slab: once for what it doesn't need, and once for going back.
        let ahead = turns(with[3].1, without[3].1);
        let expected = turns(2.0 * TAU * f64::from(deep / long), 0.0);
        let inside = turns(with[2].1, with[1].1);
        println!(
            "{name}: {:.4} goes through, {ahead:.4} radians ahead, {expected:.4} expected; inside \
             {inside:.4} for ten cells",
            with[3].0 / without[3].0
        );
        assert!((with[3].0 / without[3].0 - 1.0).abs() < limit);
        assert!(turns(ahead, expected).abs() < 6.0 * limit);
        close(
            "  inside",
            inside,
            10.0 * TAU / f64::from(long),
            2.0 * limit,
        );
    }
}

#[test]
fn waves_get_into_a_negative_slab_from_the_side() {
    let gpu = lavapipe();
    let (long, period) = (40.0_f32, 100_u32);
    let frequency = 1.0 / long;
    let drude = || {
        vec![Pole::Drude {
            plasma: frequency * 2.0_f32.sqrt(),
            friction: 0.0,
        }]
    };
    let plain = Rich {
        poles: drude(),
        magnetic: drude(),
        ..Rich::glass(1.0)
    };
    let grain = Grain::Along {
        first: Vec3::new(0.6, 0.8, 0.0),
        third: Vec3::Z,
    };
    let slanted = Rich::tensor(grain, [-1.0; 3], [-1.0; 3], f64::from(frequency));
    let deep = 50.0;
    // A row of sources that are later and later makes waves that go aside. It fits into the box if
    // that is as high as the waves are long along it.
    for high in [80_u32, 56] {
        let aside = f64::from(long) / f64::from(high);
        let angle = libm::asin(aside);
        for (name, matter) in [("poles", &plain), ("slanted poles", &slanted)] {
            let heard = [true, false].map(|there| {
                let matter = vec![Matter::empty(), matter.clone().into()];
                let mut settings = MaxwellSettings::<D2>::new(matter, 1.0);
                settings.edges[1] = [Edge::Wrap; 2];
                // Slopes turn around at the surface, and a wide stencil would reach across it.
                settings.stencil = Stencil::Simple;
                settings.time_step = long / period as f32;
                let mut map = Map::<D2>::new([260, high], 1.0);
                if there {
                    let block = Shape::Block {
                        lower: Vec2::new(100.0, -9.0),
                        upper: Vec2::new(100.0 + deep, 99.0),
                    };
                    map.fill(1, &block);
                }
                let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
                let row: Vec<_> = (0..high)
                    .map(|y| MaxwellSource::Dipole {
                        at: Vec2::new(30.0, y as f32),
                        towards: Vec3::Z,
                        moment: 1.0,
                        signal: Signal {
                            envelope: Envelope::Steady { rise: 8.0 * long },
                            phase: 1.0 - y as f32 / high as f32,
                            ..Signal::tone(frequency)
                        },
                    })
                    .collect();
                maxwell.set_sources(&gpu, &row);
                let places = [Vec2::new(220.0, 2.0)];
                maxwell.set_antennas(&gpu, &places, 2, period);
                run(&gpu, &mut maxwell, 80 * period);
                let heard = read(&gpu, maxwell.heard(), 0, period as usize);
                tone(&heard, 1.0 / f64::from(period))
            });
            let [with, without] = heard;
            let turns = |a: f64, b: f64| (a - b + PI).rem_euclid(TAU) - PI;
            let ahead = turns(with.1, without.1);
            let expected = 2.0 * TAU * f64::from(deep / long) * libm::cos(angle);
            let expected = turns(expected, 0.0);
            println!(
                "{name}, {:.0} degrees: {:.4} goes through, {ahead:.4} radians ahead, {expected:.4} \
                 expected",
                angle.to_degrees(),
                with.0 / without.0
            );
            assert!((with.0 / without.0 - 1.0).abs() < 2e-3);
            assert!(turns(ahead, expected).abs() < 0.03);
        }
    }
}

/// What light there is that a thing scatters, as the width of a line in waves on which as much falls:
/// from the difference between the fields with it and without it, through a square around it.
fn shadow(gpu: &GpuContext, matter: &[Matter], map: &Map<D2>, long: f32, turns: u32) -> f64 {
    let side = map.size()[0] as usize;
    let quarter = 24;
    let step = long / (4 * quarter) as f32;
    let fields = [true, false].map(|there| {
        let mut settings = MaxwellSettings::<D2>::new(matter.to_vec(), 1.0);
        settings.polarisation = Polarisation::Within;
        settings.stencil = WIDE;
        settings.time_step = step;
        let map = if there {
            map.clone()
        } else {
            Map::new(map.size(), 1.0)
        };
        let mut maxwell = Maxwell::new(gpu, settings, map).expect("valid settings");
        let at = Vec2::new(16.0, side as f32 / 2.0);
        let source = beam_at(at, f32::INFINITY, long, 4.0 * long, Vec3::Y);
        maxwell.set_sources(gpu, &[source]);
        run(gpu, &mut maxwell, 4 * quarter * turns);
        let one = read(gpu, maxwell.values(), 0, 3 * side * side);
        run(gpu, &mut maxwell, quarter);
        let two = read(gpu, maxwell.values(), 0, 3 * side * side);
        [one, two]
    });
    // The magnetic field out of the plane is in the middle of cells, and first among the values. The
    // electric one along an axis is half a cell off across it.
    let value = |k: usize, part: usize, x: usize, y: usize| {
        let i = part * side * side + y * side + x;
        fields[0][k][i] - fields[1][k][i]
    };
    let (low, high) = (24, side - 24);
    let mut sum = 0.0;
    for k in 0..2 {
        for i in low..high {
            for (at, sign) in [(low, -1.0), (high, 1.0)] {
                let magnetic = (value(k, 0, at, i) + value(k, 0, at - 1, i)) / 2.0;
                sum += sign * value(k, 2, at, i) * magnetic;
                let magnetic = (value(k, 0, i, at) + value(k, 0, i, at - 1)) / 2.0;
                sum -= sign * value(k, 1, i, at) * magnetic;
            }
        }
    }
    // How bright the light is where the thing would be. It isn't quite even, because it ends at the
    // sides.
    let (mut bright, mut many) = (0.0, 0.0);
    for y in side / 2 - 20..side / 2 + 20 {
        for x in side / 2 - 20..side / 2 + 20 {
            bright += fields[1]
                .iter()
                .map(|field| libm::pow(field[y * side + x], 2.0))
                .sum::<f64>();
            many += 1.0;
        }
    }
    sum / (bright / many) / f64::from(long)
}

#[test]
fn a_cloak_makes_a_thing_look_small() {
    let gpu = lavapipe();
    let looks = 0.2;
    let small = known::metal_rod(looks)[1];
    let mut off = vec![];
    for long in [24.0_f32, 36.0] {
        let side = (7.0 * long) as u32 + 2;
        let centre = Vec2::splat(side as f32 / 2.0);
        let inner = 0.8 * long;
        let metal = |map: &mut Map<D2>| {
            let radius = inner;
            map.fill(1, &Shape::Ball { centre, radius });
        };
        let mut map = Map::<D2>::new([side; 2], 1.0);
        metal(&mut map);
        let mut matter = vec![Matter::empty(), Matter::Metal];
        let bare = shadow(&gpu, &matter, &map, long, 20);
        close("bare metal", bare, known::metal_rod(0.8)[1], 0.1);
        let cloak = Cloak::<D2> {
            centre,
            inner,
            outer: 1.8 * long,
            looks: looks as f32 * long,
            frequency: 1.0 / long,
            layers: 24,
        };
        map = Map::new([side; 2], 1.0);
        cloak.put(&mut map, &mut matter);
        metal(&mut map);
        let got = shadow(&gpu, &matter, &map, long, 40);
        println!(
            "with a cloak and {long} cells for a wave: {got:.3} waves, {small:.3} for a rod of the \
             size it looks, {:.1} times less than bare",
            bare / got
        );
        assert!(got < 0.45 * bare);
        off.push(got - small);
    }
    // The metal is made of cells, so the error falls as they get smaller, but not with their square.
    assert!(off[1] > 0.0 && off[1] < 0.75 * off[0], "{off:?}");
}
