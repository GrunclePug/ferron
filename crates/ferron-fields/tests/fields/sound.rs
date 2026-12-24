//! Sound against a plain version and against formulas.

use std::f64::consts::{PI, TAU};

use ferron_core::glam::{Vec2, Vec3};
use ferron_fields::{
    Beam, D2, D3, Dim, Edge, Envelope, FieldError, Map, Medium, Shape, Signal, Sound,
    SoundSettings, SoundSource, Stencil,
};
use ferron_gpu::GpuContext;

use crate::common::{Line, lavapipe, lines, noise, read, submit, tone, worst};

const WIDE: Stencil = Stencil::Wide { shortest: 4.0 };

/// A made-up gas in which sound goes one length in one unit of time.
const GAS: Medium = Medium::Fluid {
    density: 1.0,
    speed: 1.0,
};
const WALL: Medium = Medium::Wall { absorption: 0.0 };

/// A closed room with steps of some part of the longest.
fn room<D: Dim>(media: Vec<Medium>, stencil: Stencil, spacing: f32, part: f32) -> SoundSettings<D> {
    let mut settings = SoundSettings::air(spacing);
    settings.media = media;
    settings.edges = D::per_axis(|_| [Edge::Wall; 2]);
    settings.stencil = stencil;
    settings.time_step = part * settings.longest_time_step(spacing);
    settings
}

fn run<D: Dim>(gpu: &GpuContext, sound: &mut Sound<D>, steps: u32) {
    submit(gpu, |encoder| sound.encode(gpu, encoder, steps));
}

fn sizes<D: Dim>(map: &Map<D>) -> [usize; 3] {
    std::array::from_fn(|axis| {
        if axis < D::AXES {
            map.size()[axis] as usize
        } else {
            1
        }
    })
}

/// The same method on the CPU with `f64`. Cells hold one material each.
fn plain<D: Dim>(settings: &SoundSettings<D>, map: &Map<D>, start: &[f32], steps: u32) -> Vec<f64> {
    let size = sizes(map);
    let count: usize = size.iter().product();
    let mut values: Vec<f64> = start.iter().copied().map(f64::from).collect();
    let (pressure, velocity) = values.split_at_mut(count);
    let step = f64::from(settings.time_step) / f64::from(map.spacing());
    let weights = settings.weights(map.spacing());
    let of = |cell: usize| match settings.media[usize::from(map.material(cell))] {
        Medium::Fluid { density, speed } => Some((f64::from(density), f64::from(speed))),
        Medium::Wall { .. } => None,
    };
    for _ in 0..steps {
        let mut spread = vec![0.0; count];
        for axis in 0..D::AXES {
            let velocity = &mut velocity[axis * count..][..count];
            lines(size, axis, |cells| {
                let len = cells.len();
                let wraps = settings.edges[axis][0] == Edge::Wrap;
                let walls = (0..len).map(|i| {
                    let below = (i > 0 || wraps).then(|| of(cells[(i + len - 1) % len]));
                    of(cells[i]).is_none() || below.flatten().is_none()
                });
                let line = Line {
                    walls: walls.collect(),
                    wraps,
                };
                let middles: Vec<f64> = cells.iter().map(|&cell| pressure[cell]).collect();
                let slopes = line.of_middles(&middles, weights.values());
                for i in 0..len {
                    let (Some(own), Some(below)) = (of(cells[i]), of(cells[(i + len - 1) % len]))
                    else {
                        velocity[cells[i]] = 0.0;
                        continue;
                    };
                    let density = (own.0 + below.0) / 2.0;
                    velocity[cells[i]] = if line.walls[i] {
                        0.0
                    } else {
                        velocity[cells[i]] - step / density * slopes[i]
                    };
                }
                let faces: Vec<f64> = cells.iter().map(|&cell| velocity[cell]).collect();
                let slopes = line.of_faces(&faces, weights.values());
                for (&cell, slope) in cells.iter().zip(slopes) {
                    spread[cell] += slope;
                }
            });
        }
        for cell in 0..count {
            pressure[cell] = match of(cell) {
                Some((density, speed)) => {
                    pressure[cell] - step * density * speed * speed * spread[cell]
                }
                None => 0.0,
            };
        }
    }
    values
}

fn matches_the_plain_version<D: Dim>(size: D::PerAxis<u32>, stencil: Stencil, edges: [Edge; 3]) {
    let gpu = lavapipe();
    let heavy = Medium::Fluid {
        density: 3.0,
        speed: 0.7,
    };
    let mut settings = room::<D>(vec![GAS, WALL, heavy], stencil, 0.5, 0.9);
    settings.edges = D::per_axis(|axis| [edges[axis]; 2]);
    let mut map = Map::<D>::new(size, 0.5);
    let upper = map.upper();
    let block = |from: f32, to: f32| Shape::Block {
        lower: D::vec(|axis| (from * upper[axis] / 0.5).round() * 0.5),
        upper: D::vec(|axis| (to * upper[axis] / 0.5).round() * 0.5),
    };
    map.fill(2, &block(0.5, 1.0));
    map.fill(1, &block(0.35, 0.6));
    map.fill(1, &block(0.0, 0.1));
    let count: u32 = (0..D::AXES).map(|axis| size[axis]).product();
    let start = noise(3, count as usize * (D::AXES + 1));
    // Forget what the walls would remove anyway.
    let steps = 40;
    let expected = plain(&settings, &map, &start, steps);
    let mut sound = Sound::new(&gpu, settings, map).expect("valid settings");
    submit(&gpu, |encoder| {
        sound
            .encode_values(&gpu, encoder, &start)
            .expect("the size is right");
        sound.encode(&gpu, encoder, steps);
    });
    let got = read(&gpu, sound.values(), 0, start.len());
    let (off, most) = worst(&expected, &got);
    println!("{}D {stencil:?} {edges:?}: {off:.1e} of {most:.2}", D::AXES);
    assert!(off < 4e-6 * most, "{off:e} of {most}");
}

#[test]
fn gpu_and_cpu_agree() {
    use Edge::{Wall, Wrap};
    for stencil in [Stencil::Simple, WIDE] {
        matches_the_plain_version::<D2>([70, 33], stencil, [Wall; 3]);
        matches_the_plain_version::<D2>([33, 40], stencil, [Wrap, Wall, Wall]);
        matches_the_plain_version::<D3>([24, 17, 20], stencil, [Wall, Wrap, Wrap]);
    }
}

/// How fast waves go in a box that wraps around, compared with what the weights say.
fn check_speed<D: Dim>(stencil: Stencil, turns: [u32; 3], side: u32) {
    let gpu = lavapipe();
    let mut settings = room::<D>(vec![GAS], stencil, 1.0, 0.7);
    settings.edges = D::per_axis(|_| [Edge::Wrap; 2]);
    let map = Map::<D>::new(D::per_axis(|_| side), 1.0);
    let wave: [f64; 3] = turns.map(|turns| TAU * f64::from(turns) / f64::from(side));
    let steep = libm::sqrt(wave.iter().map(|k| k * k).sum::<f64>());
    let direction = wave.map(|k| k / steep);
    let step = f64::from(settings.time_step);
    let expected = settings.weights(1.0).speed(step, direction, TAU / steep);
    // Per step, on the grid.
    let turn = expected * steep * step;
    let size = sizes(&map);
    let count: usize = size.iter().product();
    let mut start = vec![0.0; count * (D::AXES + 1)];
    let weights = settings.weights(1.0);
    for i in 0..count {
        let cell = [i % size[0], i / size[0] % size[1], i / size[0] / size[1]];
        let phase = |lower: usize| -> f64 {
            (0..3)
                .map(|a| wave[a] * (cell[a] as f64 + if a == lower { 0.0 } else { 0.5 }))
                .sum()
        };
        start[i] = libm::cos(phase(3)) as f32;
        for axis in 0..D::AXES {
            // What a step makes of the pressure half a step earlier.
            let slope: f64 = weights
                .values()
                .iter()
                .enumerate()
                .map(|(j, w)| 2.0 * w * libm::sin((j as f64 + 0.5) * wave[axis]))
                .sum();
            let strength = step * slope / (2.0 * libm::sin(turn / 2.0));
            start[(axis + 1) * count + i] = (strength * libm::cos(phase(axis) + turn / 2.0)) as f32;
        }
    }
    let mut sound = Sound::new(&gpu, settings, map).expect("valid settings");
    let steps = 200;
    submit(&gpu, |encoder| {
        sound
            .encode_values(&gpu, encoder, &start)
            .expect("the size is right");
        sound.encode(&gpu, encoder, steps);
    });
    let got = read(&gpu, sound.values(), 0, count);
    let (mut real, mut imaginary) = (0.0, 0.0);
    for (i, value) in got.iter().enumerate() {
        let cell = [i % size[0], i / size[0] % size[1], i / size[0] / size[1]];
        let phase: f64 = (0..3).map(|a| wave[a] * (cell[a] as f64 + 0.5)).sum();
        let (sin, cos) = libm::sincos(phase);
        real += value * cos;
        imaginary += value * sin;
    }
    let size = libm::hypot(real, imaginary) * 2.0 / count as f64;
    let turned = f64::from(steps) * turn;
    let phase = libm::atan2(imaginary, real);
    let off = libm::remainder(phase - turned, TAU) / turned;
    println!(
        "{}D {stencil:?}, {:.1} cells: speed {expected:.6}, off by {off:.1e}, amplitude {size:.6}",
        D::AXES,
        TAU / steep
    );
    assert!(
        off.abs() < 2e-6 && (size - 1.0).abs() < 1e-5,
        "{off:e} {size}"
    );
}

#[test]
fn waves_go_as_fast_as_the_method_says() {
    for stencil in [Stencil::Simple, WIDE] {
        for turns in [[2, 0, 0], [8, 0, 0], [5, 5, 0], [3, 7, 0]] {
            check_speed::<D2>(stencil, turns, 32);
        }
        for turns in [[4, 0, 0], [2, 2, 2], [1, 3, 2]] {
            check_speed::<D3>(stencil, turns, 16);
        }
    }
}

/// The frequency of a standing wave in a closed box that is `size` cells wide, compared with the
/// formula.
fn resonance<D: Dim>(stencil: Stencil, size: D::PerAxis<u32>, waves: [u32; 3]) -> f64 {
    let gpu = lavapipe();
    let settings = room::<D>(vec![GAS], stencil, 1.0, 0.5);
    let step = f64::from(settings.time_step);
    let map = Map::<D>::new(size, 1.0);
    let size = sizes(&map);
    let count: usize = size.iter().product();
    let steep: [f64; 3] =
        std::array::from_fn(|axis| PI * f64::from(waves[axis]) / size[axis] as f64);
    let start: Vec<f32> = (0..count * (D::AXES + 1))
        .map(|i| {
            let cell = [i % size[0], i / size[0] % size[1], i / size[0] / size[1]];
            if i < count {
                let part = |a: usize| libm::cos(steep[a] * (cell[a] as f64 + 0.5));
                (part(0) * part(1) * part(2)) as f32
            } else {
                0.0
            }
        })
        .collect();
    let mut sound = Sound::new(&gpu, settings, map).expect("valid settings");
    sound.set_microphones(&gpu, &[D::vec(|_| 0.5)], 4000);
    submit(&gpu, |encoder| {
        sound
            .encode_values(&gpu, encoder, &start)
            .expect("the size is right");
        sound.encode(&gpu, encoder, 4000);
    });
    let heard = read(&gpu, sound.heard(), 0, 4000);
    let expected = libm::sqrt(steep.iter().map(|k| k * k).sum::<f64>()) / TAU;
    // The first and the last time that it goes through zero upwards.
    let times: Vec<f64> = heard
        .windows(2)
        .enumerate()
        .filter(|(_, pair)| pair[0] < 0.0 && pair[1] >= 0.0)
        .map(|(i, pair)| (i as f64 + pair[0] / (pair[0] - pair[1])) * step)
        .collect();
    let (first, last) = (times[0], times[times.len() - 1]);
    (times.len() - 1) as f64 / (last - first) / expected - 1.0
}

#[test]
fn boxes_sound_at_the_right_pitch() {
    for (stencil, limit) in [(Stencil::Simple, 0.025), (WIDE, 1.2e-3)] {
        for (name, off) in [
            ("2D", resonance::<D2>(stencil, [40, 30], [4, 3, 0])),
            ("2D", resonance::<D2>(stencil, [40, 30], [10, 0, 0])),
            ("3D", resonance::<D3>(stencil, [20, 16, 12], [2, 2, 1])),
        ] {
            println!("{name} {stencil:?}: off by {off:.1e}");
            assert!(off.abs() < limit, "{off:e}");
        }
    }
    // Half the spacing, a quarter of the error.
    let [coarse, fine] =
        [1, 2].map(|n| resonance::<D2>(Stencil::Simple, [20 * n, 16 * n], [2, 1, 0]));
    println!("order: {:.3}", libm::log2(coarse / fine));
    assert!((libm::log2(coarse / fine) - 2.0).abs() < 0.03);
}

#[test]
fn closed_rooms_keep_the_energy() {
    let gpu = lavapipe();
    let water = Medium::Fluid {
        density: 5.0,
        speed: 1.4,
    };
    let settings = room::<D2>(vec![GAS, WALL, water], WIDE, 1.0, 1.0);
    let mut map = Map::<D2>::new([64, 48], 1.0);
    let ball = |x, y, radius| Shape::Ball {
        centre: Vec2::new(x, y),
        radius,
    };
    map.fill(2, &ball(20.0, 20.0, 12.3));
    map.fill(1, &ball(42.0, 25.0, 9.1));
    let mut sound = Sound::new(&gpu, settings, map).expect("valid settings");
    sound.poke(Vec2::new(15.0, 30.0), 6.0, 1.0);
    run(&gpu, &mut sound, 1);
    let start = sound.energy(&gpu).expect("read the energy");
    for steps in [10, 100, 1000, 10_000] {
        run(&gpu, &mut sound, steps);
        let off = sound.energy(&gpu).expect("read the energy") / start - 1.0;
        println!("after {} steps: {off:.1e}", sound.steps());
        assert!(off.abs() < 2e-5, "{off:e}");
    }
}

/// What comes back from open edges, compared with the strongest that got there. The other grid is
/// so large that nothing can come back.
fn echo<D: Dim>(small: u32, large: u32, steps: u32, wave: f32) -> f64 {
    let gpu = lavapipe();
    // Right in front of the layer, beside the speaker and in the corner.
    let near = small as f32 / 2.0 - 11.5;
    let [small, large] = [small, large].map(|size| {
        let mut settings = SoundSettings::<D>::air(1.0);
        settings.media = vec![GAS];
        settings.time_step = 0.7 * settings.longest_time_step(1.0);
        let middle = size as f32 / 2.0;
        let map = Map::<D>::new(D::per_axis(|_| size), 1.0);
        let mut sound = Sound::new(&gpu, settings, map).expect("valid settings");
        let speaker = SoundSource::Speaker {
            at: D::vec(|_| middle),
            radius: 2.0,
            flow: 1.0,
            signal: Signal::burst(1.0 / wave, 0.6),
        };
        sound.set_sources(&gpu, &[speaker]);
        let beside = D::vec(|axis| middle + if axis == 0 { near } else { 0.5 });
        sound.set_microphones(&gpu, &[beside, D::vec(|_| middle + near)], steps);
        run(&gpu, &mut sound, steps);
        read(&gpu, sound.heard(), 0, steps as usize * 2)
    });
    let (off, most) = worst(&large, &small);
    off / most
}

#[test]
fn open_edges_send_little_back() {
    for (name, wave, off, limit) in [
        ("2D", 6.0, echo::<D2>(64, 320, 500, 6.0), 1.5e-3),
        ("2D", 20.0, echo::<D2>(64, 320, 500, 20.0), 1.5e-3),
        ("3D", 6.0, echo::<D3>(40, 100, 230, 6.0), 2e-3),
    ] {
        let loud = 20.0 * libm::log10(off);
        println!("{name}, waves of {wave} cells: {off:.1e}, or {loud:.0} dB");
        assert!(off < limit, "{off:e}");
    }
}

/// A plane wave of `wave` cells in a long tube, and what microphones at some places hear when it
/// is steady: amplitude and phase.
fn tube(
    gpu: &GpuContext,
    settings: SoundSettings<D2>,
    map: Map<D2>,
    wave: f32,
    places: &[f32],
) -> Vec<(f64, f64)> {
    // A period is this many steps.
    let period = (wave / 0.3).round() as u32;
    let mut settings = settings;
    settings.time_step = wave / period as f32;
    settings.edges = [settings.edges[0], [Edge::Wrap; 2]];
    let step = f64::from(settings.time_step);
    let mut sound = Sound::new(gpu, settings, map).expect("valid settings");
    sound.set_sources(
        gpu,
        &[SoundSource::Beam(Beam {
            at: Vec2::new(30.0, 4.0),
            towards: Vec2::X,
            width: f32::INFINITY,
            focus: None,
            amplitude: 1.0,
            signal: Signal {
                envelope: Envelope::Steady { rise: 60.0 },
                ..Signal::tone(1.0 / wave)
            },
        })],
    );
    let places: Vec<Vec2> = places.iter().map(|x| Vec2::new(*x, 4.0)).collect();
    let samples = period * 5;
    sound.set_microphones(gpu, &places, samples);
    let steps = (700.0 / step) as u32 / samples * samples;
    run(gpu, &mut sound, steps);
    let heard = read(gpu, sound.heard(), 0, samples as usize * places.len());
    (0..places.len())
        .map(|i| {
            let one: Vec<f64> = heard
                .iter()
                .skip(i)
                .step_by(places.len())
                .copied()
                .collect();
            tone(&one, 1.0 / f64::from(period))
        })
        .collect()
}

/// The parts of a wave that go up and down the tube, from what two microphones hear that are
/// `apart` waves from each other.
fn both_ways(heard: &[(f64, f64)], apart: f64) -> (f64, f64) {
    // p = a exp(-ikx) + b exp(ikx) at x = 0 and at x = d, as complex numbers.
    let complex = |(size, phase): (f64, f64)| {
        let (sin, cos) = libm::sincos(phase);
        [size * cos, size * sin]
    };
    let [p, q] = [complex(heard[0]), complex(heard[1])];
    let (sin, cos) = libm::sincos(TAU * apart);
    let part = |sign: f64| {
        // q - p exp(+-ikd), over 2 sin(kd).
        let real = q[0] - (p[0] * cos - sign * p[1] * sin);
        let imaginary = q[1] - (p[1] * cos + sign * p[0] * sin);
        libm::hypot(real, imaginary) / (2.0 * sin.abs())
    };
    (part(1.0), part(-1.0))
}

#[test]
fn beams_go_one_way() {
    let gpu = lavapipe();
    let mut settings = SoundSettings::<D2>::air(1.0);
    settings.media = vec![GAS];
    let heard = tube(
        &gpu,
        settings,
        Map::new([200, 8], 1.0),
        12.0,
        &[14.5, 100.5, 150.5],
    );
    println!("ahead {:.5}, behind {:.1e}", heard[1].0, heard[0].0);
    assert!((heard[1].0 - 1.0).abs() < 6e-3 && (heard[2].0 - 1.0).abs() < 6e-3);
    assert!(heard[0].0 < 1e-4);
}

#[test]
fn walls_take_in_what_they_should() {
    let gpu = lavapipe();
    for absorption in [0.0, 0.3, 0.9, 1.0] {
        // Once with the edge of the grid, and once with a wall in it.
        for inside in [false, true] {
            let mut settings = SoundSettings::<D2>::air(1.0);
            settings.media = vec![GAS, Medium::Wall { absorption }];
            settings.edges[0] = [Edge::Open, if inside { Edge::Open } else { Edge::Wall }];
            settings.absorption[0][1] = absorption;
            let mut map = Map::new([200, 8], 1.0);
            if inside {
                map.fill(
                    1,
                    &Shape::Half {
                        at: Vec2::new(170.0, 0.0),
                        normal: -Vec2::X,
                    },
                );
            }
            let heard = tube(&gpu, settings, map, 12.0, &[100.5, 103.5]);
            let (up, down) = both_ways(&heard, 0.25);
            let [low, high] = [up.min(down), up.max(down)];
            // It is a little less than asked for, because the pressure half a cell away counts.
            let part = 1.0 - (low / high) * (low / high);
            println!("absorption {absorption}: {part:.4} stays there");
            assert!((part - f64::from(absorption)).abs() < 0.032);
        }
    }
}

#[test]
fn sound_splits_where_media_meet() {
    // Between the two, as much goes through as their densities and speeds say.
    let gpu = lavapipe();
    for (density, speed) in [(1.0_f32, 0.6_f32), (4.0, 1.0), (0.2, 1.0)] {
        let resistance = f64::from(density * speed);
        let expected = (resistance - 1.0) / (resistance + 1.0);
        // Waves of 12 cells, and of twice as many.
        let off = [1.0_f32, 2.0].map(|n| {
            let mut settings = SoundSettings::<D2>::air(1.0);
            settings.media = vec![GAS, Medium::Fluid { density, speed }];
            settings.stencil = Stencil::Wide { shortest: 6.0 };
            let mut map = Map::new([260, 8], 1.0);
            map.fill(
                1,
                &Shape::Half {
                    at: Vec2::new(150.0, 0.0),
                    normal: -Vec2::X,
                },
            );
            let places = [100.5, 100.5 + 3.0 * n, 200.5];
            let heard = tube(&gpu, settings, map, 12.0 * n, &places);
            let (up, down) = both_ways(&heard, 0.25);
            let [low, high] = [up.min(down), up.max(down)];
            println!(
                "density {density}, speed {speed}: {:.4} comes back, {:.4}; {:.4} goes on, {:.4}",
                low / high,
                expected.abs(),
                heard[2].0 / high,
                1.0 + expected
            );
            assert!((heard[2].0 / high - 1.0 - expected).abs() < 2.5e-2);
            (low / high - expected.abs()).abs()
        });
        assert!(off[0] < 2.5e-2 && off[1] < off[0] / 3.0, "{off:?}");
    }
}

#[test]
fn a_speaker_is_as_loud_as_the_formula_says() {
    let gpu = lavapipe();
    let mut settings = SoundSettings::<D3>::air(0.05);
    settings.time_step = 1.0 / 1000.0 / 30.0;
    let map = Map::<D3>::new([64; 3], 0.05);
    let mut sound = Sound::new(&gpu, settings, map).expect("valid settings");
    // A tone of 1 kHz, so 34 cm or 7 cells for a wave.
    let frequency = 1000.0;
    let flow = 1e-3;
    let at = Vec3::splat(1.625);
    let speaker = SoundSource::Speaker {
        at,
        radius: 0.0,
        flow: flow as f32,
        signal: Signal::tone(frequency as f32),
    };
    sound.set_sources(&gpu, &[speaker]);
    let places = [
        Vec3::new(0.5, 0.0, 0.0),
        Vec3::new(0.8, 0.0, 0.0),
        Vec3::new(0.5, 0.5, 0.0),
        Vec3::new(0.4, 0.45, 0.5),
    ];
    sound.set_microphones(&gpu, &places.map(|place| at + place), 60);
    run(&gpu, &mut sound, 420);
    let heard = read(&gpu, sound.heard(), 0, 240);
    for (i, place) in places.iter().enumerate() {
        let one: Vec<f64> = heard.iter().skip(i).step_by(4).copied().collect();
        let far = f64::from(place.length());
        let expected = 1.204 * TAU * frequency * flow / (4.0 * PI * far);
        let got = tone(&one, 1.0 / 30.0).0;
        println!("at {far:.3} m: {got:.5} Pa, {expected:.5}");
        assert!((got / expected - 1.0).abs() < 0.015, "{got} {expected}");
    }
}

#[test]
fn runs_repeat_and_can_be_split() {
    let gpu = lavapipe();
    let end = |parts: &[u32]| {
        let settings = SoundSettings::<D2>::air(0.1);
        let map = Map::new([80, 60], 0.1);
        let mut sound = Sound::new(&gpu, settings, map).expect("valid settings");
        let speaker = SoundSource::Speaker {
            at: Vec2::new(3.0, 2.0),
            radius: 0.2,
            flow: 1.0,
            signal: Signal::tone(600.0),
        };
        sound.set_sources(&gpu, &[speaker]);
        for steps in parts {
            run(&gpu, &mut sound, *steps);
        }
        read(&gpu, sound.values(), 0, 80 * 60 * 3)
    };
    let one = end(&[150]);
    assert!(one.iter().any(|value| *value != 0.0));
    assert!(one == end(&[150]) && one == end(&[1, 80, 69]));
}

#[test]
fn bad_settings_are_refused() {
    let gpu = lavapipe();
    let map = || Map::<D2>::new([64, 64], 1.0);
    let good = SoundSettings::<D2>::air(1.0);
    let refuse = |change: fn(&mut SoundSettings<D2>)| {
        let mut settings = good.clone();
        change(&mut settings);
        Sound::new(&gpu, settings, map()).err().expect("refused")
    };
    assert!(matches!(
        refuse(|s| s.time_step *= 1.3),
        FieldError::TimeStep { .. }
    ));
    assert!(matches!(
        refuse(|s| s.edges[1] = [Edge::Wrap, Edge::Open]),
        FieldError::Wrap(1)
    ));
    assert!(matches!(
        refuse(|s| s.layer.depth = 40),
        FieldError::Size { axis: 0, .. }
    ));
    assert!(matches!(
        refuse(|s| s.media.clear()),
        FieldError::Setting { .. }
    ));
    let mut other = map();
    other.fill(
        7,
        &Shape::Ball {
            centre: Vec2::splat(30.0),
            radius: 5.0,
        },
    );
    assert!(matches!(
        Sound::new(&gpu, good, other),
        Err(FieldError::Material { found: 7, .. })
    ));
}
