//! Matter that light changes: its index, solitons, and light of other colours, against formulas.

use std::f64::consts::{PI, TAU};

use ferron_core::glam::{Vec2, Vec3};
use ferron_fields::{
    Beam, D2, D3, Dim, Edge, Envelope, Late, Map, Matter, Maxwell, MaxwellSettings, MaxwellSource,
    Pole, Rich, Shape, Signal, Stencil, known,
};
use ferron_gpu::GpuContext;

use crate::common::{close, lavapipe, noise, read, submit, tone};
use crate::maxwell::{cavity, parts, plane, run};

const WIDE: Stencil = Stencil::Wide { shortest: 8.0 };

/// How strong a wave with some turns along the first axis is in each electric part, and its phase.
fn wave_of<D: Dim>(
    gpu: &GpuContext,
    maxwell: &Maxwell<D>,
    parts: usize,
    turns: f64,
) -> Vec<[f64; 2]> {
    let cells = maxwell.map().cells().len();
    let long = maxwell.map().size()[0] as usize;
    let values = read(gpu, maxwell.values(), 0, parts * cells);
    let one = |part: usize| {
        let (mut real, mut imaginary) = (0.0, 0.0);
        for (i, value) in values[part * cells..][..cells].iter().enumerate() {
            let (sin, cos) = libm::sincos(TAU * turns * (i % long) as f64 / long as f64);
            real += value * cos;
            imaginary += value * sin;
        }
        let scale = 2.0 / cells as f64;
        [
            scale * libm::hypot(real, imaginary),
            libm::atan2(imaginary, real),
        ]
    };
    (0..parts).map(one).collect()
}

/// By how much slower than weak light a wave turns that goes around, as a part of its turns.
fn slowed(matter: &Rich, amplitude: f64, circular: bool, wait: u32) -> f64 {
    let gpu = lavapipe();
    let long = 20;
    let steps = 1200;
    let index = f64::from(matter.permittivity).sqrt();
    let phases = [1e-3, amplitude].map(|amplitude| {
        let mut settings = MaxwellSettings::<D3>::new(vec![matter.clone().into()], 1.0);
        settings.edges = [[Edge::Wrap; 2]; 3];
        settings.stencil = WIDE;
        settings.time_step = 0.25;
        let map = Map::<D3>::new([long, 4, 4], 1.0);
        let wave = [TAU / f64::from(long), 0.0, 0.0];
        let start = |towards| plane(&settings, &map, wave, index, towards, |_| 1.0).0;
        let mut start = if circular {
            // The second part is a quarter of a wave behind.
            let [one, two] = [start([0.0, 1.0, 0.0]), start([0.0, 0.0, 1.0])];
            let row = |i: usize| i / long as usize * long as usize;
            (0..one.len())
                .map(|i| one[i] + two[row(i) + (i + long as usize / 4) % long as usize])
                .collect()
        } else {
            start([0.0, 0.6, 0.8])
        };
        start
            .iter_mut()
            .for_each(|value| *value *= amplitude as f32);
        let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
        submit(&gpu, |encoder| {
            maxwell
                .encode_values(&gpu, encoder, &start)
                .expect("the size is right");
        });
        let phase = |maxwell: &Maxwell<D3>| wave_of(&gpu, maxwell, 3, 1.0)[2][1];
        run(&gpu, &mut maxwell, wait);
        let before = phase(&maxwell);
        run(&gpu, &mut maxwell, steps);
        phase(&maxwell) - before
    });
    let turns = TAU / f64::from(long) / index * 0.25 * f64::from(steps);
    let late = phases[0] - phases[1];
    (late - TAU * (late / TAU).round()) / turns
}

#[test]
fn bright_light_slows_itself_down() {
    // Weak enough that the wave doesn't get steep, and long enough that the little that goes back at the
    // start doesn't matter.
    let amplitude = 0.2;
    let kerr = Rich {
        kerr: 0.12,
        ..Rich::glass(1.5)
    };
    let index = 2.25;
    let square = amplitude * amplitude;
    // Along a line, the fourth power counts, and with circular light the field is always as strong.
    let expected = 0.5 * 0.75 * 0.12 * square / index;
    close(
        "along a line",
        slowed(&kerr, amplitude, false, 0).abs(),
        expected,
        0.02,
    );
    let expected = 0.5 * 0.12 * square / index;
    close(
        "circular",
        slowed(&kerr, amplitude, true, 0).abs(),
        expected,
        0.02,
    );
    // What is late follows the mean, so the way of the field doesn't matter to it, only its power.
    let late = Rich {
        late: Some(Late {
            strength: 0.12,
            frequency: 0.004,
            friction: 0.03,
        }),
        ..Rich::glass(1.5)
    };
    let expected = 0.5 * 0.12 * square / 2.0 / index;
    close(
        "late",
        slowed(&late, amplitude, false, 2000).abs(),
        expected,
        0.02,
    );
}

#[test]
fn light_that_is_late_feeds_light_of_a_lower_frequency() {
    // Strong light goes around, and weak light the other way that turns more slowly, by as much as
    // the atoms like to swing.
    let gpu = lavapipe();
    let (long, strong, weak) = (160, 10.0, 8.0);
    let index = 1.5;
    let turn = |turns: f64| TAU * turns / f64::from(long) / index;
    let apart = turn(strong) - turn(weak);
    let late = Late {
        strength: 0.02,
        frequency: (apart / TAU) as f32,
        friction: (0.25 * apart) as f32,
    };
    let matter = Rich {
        late: Some(late),
        ..Rich::glass(index as f32)
    };
    let mut settings = MaxwellSettings::<D2>::new(vec![matter.into()], 1.0);
    settings.edges = [[Edge::Wrap; 2]; 2];
    settings.stencil = WIDE;
    settings.time_step = 0.4;
    let map = Map::<D2>::new([long, 4], 1.0);
    let wave = |turns: f64| [TAU * turns / f64::from(long), 0.0, 0.0];
    let start = |turns| {
        plane(&settings, &map, wave(turns), index, [0.0, 0.0, 1.0], |_| {
            1.0
        })
        .0
    };
    let amplitude = 0.6;
    let start: Vec<f32> = start(strong)
        .iter()
        .zip(start(-weak))
        .map(|(a, b)| amplitude as f32 * a + 1e-3 * b)
        .collect();
    let step = f64::from(settings.time_step);
    let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
    submit(&gpu, |encoder| {
        maxwell
            .encode_values(&gpu, encoder, &start)
            .expect("the size is right");
    });
    let mut last = 0.0;
    let mut grows = 0.0;
    for part in 0..2 {
        run(&gpu, &mut maxwell, 3000);
        let now = wave_of(&gpu, &maxwell, 1, weak)[0][0];
        if part > 0 {
            grows = libm::log(now / last) / (3000.0 * step);
        }
        last = now;
    }
    // At its own frequency, what swings is as many times stronger as it turns before it fades.
    let quality = apart / f64::from(late.friction);
    let gain = 0.5 * f64::from(late.strength) * amplitude * amplitude * quality;
    let slow = turn(weak) * gain / (2.0 * index * index);
    // The atoms take some time to follow, so fast growth is a little slower than that.
    let lag = 2.0 / f64::from(late.friction);
    let expected = (libm::sqrt(1.0 + 4.0 * slow * lag) - 1.0) / (2.0 * lag);
    close("growth", grows, expected, 0.06);
}

/// A sheet of light in 2D that holds itself together, and one that is too weak for that.
#[test]
fn a_sheet_of_light_keeps_its_shape() {
    let gpu = lavapipe();
    // In glass without colours, light of three times the frequency would keep in step and take
    // energy away. A pole at 3.2 times the frequency stops that.
    let bound = 0.5 / (1.0 - 1.0 / (3.2 * 3.2));
    let index = libm::sqrt(1.75 + bound);
    let (kerr, amplitude) = (0.3, 0.35);
    let long = 80.0;
    // Four waves fit in the way ahead. The radians in empty space follow from that.
    let ahead = TAU * 4.0 / long;
    let mut wave = ahead / index;
    for _ in 0..50 {
        wave *= ahead / known::sheet_soliton(index, kerr, amplitude, wave)[1];
    }
    let [narrow, _] = known::sheet_soliton(index, kerr, amplitude, wave);
    let wide = 400;
    let mut left = vec![];
    for part in [1.0, 0.1] {
        let matter = Rich {
            permittivity: 1.75,
            poles: vec![Pole::Lorentz {
                strength: 0.5,
                frequency: (3.2 * wave / TAU) as f32,
                friction: 0.0,
            }],
            kerr: kerr as f32,
            ..Rich::glass(1.0)
        };
        let mut settings = MaxwellSettings::<D2>::new(vec![matter.into()], 1.0);
        settings.edges = [[Edge::Wrap; 2]; 2];
        settings.stencil = WIDE;
        let step = 0.25;
        settings.time_step = step as f32;
        let map = Map::<D2>::new([long as u32, wide], 1.0);
        let shape = |y: f64| amplitude / libm::cosh(narrow * (y - f64::from(wide) / 2.0));
        let (mut start, _) = plane(
            &settings,
            &map,
            [ahead, 0.0, 0.0],
            ahead / wave,
            [0.0, 0.0, 1.0],
            |[_, y, _]| shape(y),
        );
        // Where the light gets weaker to the sides, the magnetic field also has a part ahead.
        let along = parts(&settings)[1][0].expect("it is in the plane");
        let count = map.cells().len();
        for (i, value) in start[along * count..][..count].iter_mut().enumerate() {
            let [x, y] = [i % long as usize, i / long as usize].map(|x| x as f64);
            let y = y + 0.5;
            let falls = (shape(y + 0.01) - shape(y - 0.01)) / 0.02;
            let behind = 0.5 * step * wave;
            *value = (falls * libm::sin(ahead * x + behind) / wave) as f32;
        }
        start.iter_mut().for_each(|value| *value *= part as f32);
        let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
        submit(&gpu, |encoder| {
            maxwell
                .encode_values(&gpu, encoder, &start)
                .expect("the size is right");
        });
        // The pole swings with the light already: how far it is, and how far it went in a step.
        let far = |i: usize, behind: f64| {
            let [x, y] = [i % long as usize, i / long as usize].map(|x| x as f64);
            (part * bound * shape(y) * libm::cos(ahead * x + behind)) as f32
        };
        let mut swings: Vec<f32> = (0..count).map(|i| far(i, 0.0)).collect();
        swings.extend((0..count).map(|i| far(i, 0.0) - far(i, step * wave)));
        gpu.queue
            .write_buffer(maxwell.memory(), 0, bytemuck::cast_slice(&swings));
        // The amplitude and the phase along each row.
        let rows = |maxwell: &Maxwell<D2>| -> Vec<[f64; 2]> {
            let values = read(&gpu, maxwell.values(), 0, (long as u32 * wide) as usize);
            let rows = values.chunks_exact(long as usize);
            rows.map(|row| {
                let (size, phase) = tone(row, 4.0 / long);
                [size, phase]
            })
            .collect()
        };
        // So long that a weak one of the same width gets much wider.
        let steps = 6000;
        let time = f64::from(steps) * step;
        run(&gpu, &mut maxwell, steps);
        let after = rows(&maxwell);
        let middle = after[wide as usize / 2];
        let width = |rows: &[[f64; 2]]| {
            let power: f64 = rows.iter().map(|x| x[0] * x[0]).sum();
            let fourth: f64 = rows.iter().map(|x| libm::pow(x[0], 4.0)).sum();
            power * power / fourth
        };
        let start: Vec<[f64; 2]> = (0..wide)
            .map(|y| [part * shape(f64::from(y)), 0.0])
            .collect();
        let wider = width(&after) / width(&start);
        println!(
            "{part} as strong: {wider:.3} times as wide after {:.0} waves and {:.1} times its width",
            time * wave / TAU,
            time / index * narrow
        );
        left.push(wider);
        if part == 1.0 {
            close("  amplitude", middle[0], amplitude, 0.03);
            let phase = wave * time;
            // `tone` gives that of a sine.
            let off = (PI / 2.0 - middle[1] - phase + PI).rem_euclid(TAU) - PI;
            println!(
                "  phase after {:.1} turns: off by {off:.3} radians",
                phase / TAU
            );
            // A weak wave would be off by this much.
            let free = (ahead / index - wave) * time;
            println!("  without the light in it: {free:.1}");
            assert!(off.abs() < 0.05 * free && free > 0.5);
        }
    }
    assert!((left[0] - 1.0).abs() < 0.02 && left[1] > 1.5, "{left:?}");
}

/// Glass in which red and blue light go at different speeds.
fn prism(square: f32, kerr: f32) -> Rich {
    Rich {
        permittivity: 1.75,
        poles: vec![Pole::Lorentz {
            strength: 0.5,
            frequency: 3.2 / 60.0,
            friction: 0.0,
        }],
        square: [0.0, 0.0, square],
        kerr,
        ..Rich::glass(1.0)
    }
}

/// Send light with a wave of 60 through a long tube, and listen at these places for its amplitude
/// and that at some times its frequency. `turned` says where the matter is turned around.
fn through_a_tube(
    matter: [Rich; 3],
    turned: impl Fn(f32) -> bool,
    places: &[f32],
    times: &[f64],
) -> Vec<Vec<f64>> {
    let gpu = lavapipe();
    let period = 140;
    let mut all = vec![Matter::empty()];
    all.extend(matter.map(Matter::from));
    let mut settings = MaxwellSettings::<D2>::new(all, 1.0);
    settings.edges[1] = [Edge::Wrap; 2];
    settings.stencil = WIDE;
    settings.time_step = 60.0 / period as f32;
    let mut map = Map::<D2>::new([1100, 4], 1.0);
    for x in 60..1100 {
        let from = x as f32;
        let material = match () {
            () if x < 100 => 1,
            () if turned(from - 100.0) => 3,
            () => 2,
        };
        let block = Shape::Block {
            lower: Vec2::new(from, 0.0),
            upper: Vec2::new(from + 1.0, 4.0),
        };
        map.fill(material, &block);
    }
    let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
    let beam = Beam {
        at: Vec2::new(30.0, 2.0),
        towards: Vec2::X,
        width: f32::INFINITY,
        focus: None,
        amplitude: 1.0,
        signal: Signal {
            envelope: Envelope::Steady { rise: 600.0 },
            ..Signal::tone(1.0 / 60.0)
        },
    };
    maxwell.set_sources(
        &gpu,
        &[MaxwellSource::Beam {
            beam,
            electric: Vec3::Z,
        }],
    );
    let ears: Vec<Vec2> = places.iter().map(|x| Vec2::new(100.0 + x, 2.0)).collect();
    maxwell.set_antennas(&gpu, &ears, 2, period);
    run(&gpu, &mut maxwell, period * 55);
    let many = places.len();
    let heard = read(&gpu, maxwell.heard(), 0, many * period as usize);
    (0..many)
        .map(|i| {
            let one: Vec<f64> = heard.iter().skip(i).step_by(many).copied().collect();
            times
                .iter()
                .map(|times| tone(&one, times / f64::from(period)).0)
                .collect()
        })
        .collect()
}

/// The index of the prism for light of the first frequency times some number.
fn prism_index(times: f64) -> f64 {
    let Rich {
        permittivity,
        poles,
        ..
    } = prism(0.0, 0.0);
    let matter = Matter::Clear {
        permittivity,
        conductivity: 0.0,
        poles,
    };
    matter.permittivity(times / 60.0)[0].sqrt()
}

#[test]
fn red_light_turns_blue_as_the_formula_says() {
    let square = 0.006;
    let index = [1.0, 2.0].map(prism_index);
    let places = [0.0, 40.0, 88.0, 176.0, 264.0, 352.0, 528.0, 704.0, 880.0];
    let matter = || [prism(0.0, 0.0), prism(square, 0.0), prism(-square, 0.0)];
    let doubling = |amplitude| known::Doubling {
        amplitude,
        wave: TAU / 60.0,
        square: f64::from(square),
        index,
    };
    let flip = doubling(1.0).flip();
    println!("indices {index:.4?}, turned after {flip:.1}");
    let same = through_a_tube(matter(), |_| false, &places, &[1.0, 2.0]);
    let formula = doubling(same[0][0]);
    let most = formula.after(flip);
    for (at, got) in places.iter().zip(&same) {
        let expected = formula.after(f64::from(*at));
        println!("at {at}: {:.5}, {expected:.5} expected", got[1]);
        assert!((got[1] - expected).abs() < 0.06 * most);
    }
    // Turned around at the right places, the light goes on growing.
    let turned = |x: f32| (f64::from(x) / flip) as u32 % 2 == 1;
    let better = through_a_tube(matter(), turned, &places, &[1.0, 2.0]);
    let long = f64::from(places[8]);
    let expected = doubling(better[0][0]).after_flipping(long);
    close("turned around, at the end", better[8][1], expected, 0.05);
    assert!(better[8][1] > 4.0 * most);
}

#[test]
fn light_of_three_times_the_frequency_grows_too() {
    // Without colours, it keeps in step.
    let glass = |kerr| Rich {
        kerr,
        ..Rich::glass(1.5)
    };
    let kerr = 0.004;
    // So far that the little that goes back doesn't matter.
    let places = [0.0, 180.0, 400.0, 900.0];
    let matter = [glass(0.0), glass(kerr), glass(0.0)];
    let got = through_a_tube(matter, |_| false, &places, &[1.0, 3.0]);
    let slope = 0.375 * TAU / 60.0 * f64::from(kerr) * libm::pow(got[0][0], 3.0) / 1.5;
    for (at, got) in places.iter().zip(&got).skip(1) {
        close("three times", got[1], slope * f64::from(*at), 0.04);
    }
}

#[test]
fn two_colours_make_a_third() {
    // Two photons of the strong one become one of the weak one and one that wasn't there.
    let gpu = lavapipe();
    let (long, strong, weak) = (200, 10.0, 12.0);
    let (index, kerr) = (1.5, 0.02);
    let matter = Rich {
        kerr: kerr as f32,
        ..Rich::glass(index as f32)
    };
    let mut settings = MaxwellSettings::<D2>::new(vec![matter.into()], 1.0);
    settings.edges = [[Edge::Wrap; 2]; 2];
    settings.stencil = WIDE;
    settings.time_step = 0.4;
    let map = Map::<D2>::new([long, 4], 1.0);
    let wave = |turns: f64| [TAU * turns / f64::from(long), 0.0, 0.0];
    let start = |turns| {
        plane(&settings, &map, wave(turns), index, [0.0, 0.0, 1.0], |_| {
            1.0
        })
        .0
    };
    let start: Vec<f32> = start(strong)
        .iter()
        .zip(start(weak))
        .map(|(a, b)| 0.4 * a + 0.02 * b)
        .collect();
    let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
    submit(&gpu, |encoder| {
        maxwell
            .encode_values(&gpu, encoder, &start)
            .expect("the size is right");
    });
    run(&gpu, &mut maxwell, 1000);
    let third = 2.0 * strong - weak;
    let got = wave_of(&gpu, &maxwell, 1, third)[0][0];
    let turn = wave(third)[0] / index;
    let slope = turn * 0.75 * kerr * 0.4 * 0.4 * 0.02 / (2.0 * index * index);
    close("the third colour", got, slope * 400.0, 0.05);
}

#[test]
fn closed_boxes_with_bending_matter_keep_the_energy() {
    let gpu = lavapipe();
    let bending = Rich {
        poles: vec![Pole::Drude {
            plasma: 0.03,
            friction: 0.0,
        }],
        square: [0.05, 0.0, 0.03],
        kerr: 0.05,
        late: Some(Late {
            strength: 0.05,
            frequency: 0.02,
            friction: 0.0,
        }),
        ..Rich::glass(1.4)
    };
    let mut worst = vec![];
    for part in [0.8, 0.4] {
        let settings = cavity::<D3>(vec![bending.clone().into()], WIDE, part);
        let size = 16_usize;
        let map = Map::<D3>::new([size as u32; 3], 1.0);
        // Some of the longest waves in the box, so that steps are short for them.
        let turns = noise(4, 9);
        let mut start = vec![0.0_f32; size * size * size * 6];
        for (i, value) in start[..3 * size * size * size].iter_mut().enumerate() {
            let c = i / (size * size * size);
            let at = [i % size, i / size % size, i / (size * size) % size];
            // Zero along walls, and any strength.
            let part: f64 = (0..3)
                .filter(|&axis| axis != c)
                .map(|axis| libm::sin(PI * at[axis] as f64 / size as f64))
                .product();
            *value = 1.2 * (part as f32) * turns[c].signum();
        }
        let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
        submit(&gpu, |encoder| {
            maxwell
                .encode_values(&gpu, encoder, &start)
                .expect("the size is right");
        });
        run(&gpu, &mut maxwell, 1);
        let all =
            |maxwell: &Maxwell<D3>| -> f64 { maxwell.energy(&gpu).expect("read").iter().sum() };
        let before = all(&maxwell);
        let mut most: f64 = 0.0;
        for _ in 0..20 {
            run(&gpu, &mut maxwell, (40.0 / part) as u32);
            most = most.max((all(&maxwell) / before - 1.0).abs());
        }
        println!("steps of {part}: off by {most:.1e} at most");
        worst.push(most);
    }
    // Half the step makes a quarter of the error.
    assert!(worst[0] < 5e-3 && worst[1] < 0.4 * worst[0], "{worst:?}");
}
