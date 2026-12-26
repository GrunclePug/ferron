//! Light that goes almost straight ahead, against a plain version and against formulas: beams that
//! spread or pull themselves together, and fluids of light.

use std::f64::consts::{PI, TAU};

use ferron_core::glam::Vec2;
use ferron_fields::known::{Fluid, Waterfall, Whirls, beam_width, collapse};
use ferron_fields::{Dent, FieldError, Paraxial, ParaxialSettings};
use ferron_gpu::GpuContext;

use crate::common::{Complex, close, lavapipe, noise, read, submit, worst};

/// Light that comes back in at the other ends.
fn endless(size: [u32; 2], spacing: f32, bend: f32) -> ParaxialSettings {
    ParaxialSettings {
        open: [false; 2],
        bend,
        ..ParaxialSettings::new(size, spacing, 1.0)
    }
}

/// A beam that starts with `light` at each place.
fn beam(
    gpu: &GpuContext,
    settings: ParaxialSettings,
    light: impl Fn(f64, f64) -> [f64; 2],
) -> Paraxial {
    let [wide, high] = settings.size;
    let place = |i: u32| (f64::from(i) + 0.5) * f64::from(settings.spacing);
    let values: Vec<[f32; 2]> = (0..high)
        .flat_map(|y| (0..wide).map(move |x| (x, y)))
        .map(|(x, y)| light(place(x), place(y)).map(|part| part as f32))
        .collect();
    let beam = Paraxial::new(gpu, settings).expect("good settings");
    submit(gpu, |encoder| {
        beam.encode_values(gpu, encoder, &values).expect("fits");
    });
    beam
}

fn run(gpu: &GpuContext, beam: &mut Paraxial, steps: u32) {
    submit(gpu, |encoder| beam.encode(gpu, encoder, steps));
}

fn field(gpu: &GpuContext, beam: &Paraxial) -> Vec<Complex> {
    let [wide, high] = beam.settings().size;
    let values = read(gpu, beam.values(), 0, (2 * wide * high) as usize);
    values.chunks(2).map(|c| Complex(c[0], c[1])).collect()
}

/// How bright each cell is.
fn bright(gpu: &GpuContext, beam: &Paraxial) -> Vec<f64> {
    let [wide, high] = beam.settings().size;
    read(gpu, beam.views(), 0, (wide * high) as usize)
}

/// The same by its definition, with Fourier's sums written out.
fn plain(
    settings: &ParaxialSettings,
    dents: &[Dent],
    ground: &[f32],
    start: &[Complex],
    steps: u32,
) -> Vec<Complex> {
    let real = |value: f32| f64::from(value);
    let [wide, high] = settings.size.map(|n| n as usize);
    let (dx, wave) = (real(settings.spacing), real(settings.wave));
    let turned = |sign: f64, values: &[Complex]| -> Vec<Complex> {
        let each = |i: usize| {
            let mut sum = Complex(0.0, 0.0);
            for (j, value) in values.iter().enumerate() {
                let x = (i % wide) * (j % wide) % wide;
                let y = (i / wide) * (j / wide) % high;
                let turns = x as f64 / wide as f64 + y as f64 / high as f64;
                sum = sum + *value * Complex::turned(sign * TAU * turns);
            }
            sum
        };
        (0..values.len()).map(each).collect()
    };
    let grown = |bright: f64| real(settings.bend) * bright / (1.0 + bright / real(settings.full));
    let deep = |at: usize, cells: usize, open: bool| {
        let margin = real(settings.margin) / dx;
        let near = at.min(cells - 1 - at) as f64 + 0.5;
        if open && cells > 1 {
            (1.0 - near / margin).max(0.0)
        } else {
            0.0
        }
    };
    let mut light = start.to_vec();
    let mut far = 0.0;
    for step in 0..=steps {
        // Half a push at both ends, and whole ones between the steps. After 64, an upload is over.
        let pushes: &[f64] = match step {
            0 => &[0.5],
            _ if step == steps => &[0.5],
            64 => &[0.5, 0.5],
            _ => &[1.0],
        };
        for (number, push) in pushes.iter().enumerate() {
            let first = step > 0 && number == 0;
            let spread = if first { real(settings.step) } else { 0.0 };
            let push = push * real(settings.step);
            far += spread;
            let mut waves = turned(-1.0, &light);
            for (i, value) in waves.iter_mut().enumerate() {
                let part = |n: usize, cells: usize| {
                    let n = if 2 * n > cells { cells - n } else { n };
                    let wave = TAU * n as f64 / (cells as f64 * dx);
                    wave * wave
                };
                let square = part(i % wide, wide) + part(i / wide, high);
                *value = *value * Complex::turned(-square * spread / (2.0 * wave));
            }
            light = turned(1.0, &waves);
            for (i, value) in light.iter_mut().enumerate() {
                *value = value.times(1.0 / (wide * high) as f64);
                let at = [i % wide, i / wide];
                let mut index = real(ground[i]);
                for dent in dents {
                    let mut away: [f64; 2] = std::array::from_fn(|axis| {
                        let flat = settings.size[axis] == 1;
                        let at = if flat {
                            0.0
                        } else {
                            (at[axis] as f64 + 0.5) * dx
                        };
                        at - real(dent.at[axis]) - far * real(dent.slope[axis])
                    });
                    let along = [real(dent.along.x), real(dent.along.y)];
                    let long = along[0] * along[0] + along[1] * along[1];
                    if long > 0.0 {
                        let part = (away[0] * along[0] + away[1] * along[1]) / long;
                        let part = part.clamp(-1.0, 1.0);
                        away = [away[0] - part * along[0], away[1] - part * along[1]];
                    }
                    let square = away[0] * away[0] + away[1] * away[1];
                    let width = real(dent.width);
                    index += real(dent.depth) * libm::exp(-square / (width * width));
                }
                let [x, y] = [
                    deep(at[0], wide, settings.open[0]),
                    deep(at[1], high, settings.open[1]),
                ];
                let (margin, rest) = (real(settings.margin), real(settings.rest));
                let sound = libm::sqrt((-real(settings.bend) * rest).max(0.0));
                let fast = sound.max(TAU / (wave * margin));
                let edge = 12.0 * fast / margin * (x * x + y * y) * push;
                let bright = value.0 * value.0 + value.1 * value.1;
                let mut less = libm::exp(-real(settings.loss) / 2.0 * push);
                if rest == 0.0 {
                    less *= libm::exp(-edge);
                } else if edge > 0.0 {
                    let grows = libm::exp(2.0 * edge);
                    let after = rest * bright * grows / (rest + bright * (grows - 1.0));
                    less *= libm::sqrt(after / bright);
                }
                let mean = grown(bright) + 4.0 * grown(bright * less) + grown(bright * less * less);
                let angle = wave * (index + mean / 6.0) * push;
                *value = *value * Complex(-libm::log(1.0 / less), angle).exp();
            }
        }
    }
    light
}

#[test]
fn agrees_with_a_plain_version() {
    let gpu = lavapipe();
    let dents = [
        Dent {
            at: Vec2::new(1.4, 0.9),
            along: Vec2::ZERO,
            slope: Vec2::new(0.2, 0.1),
            width: 0.5,
            depth: -0.4,
        },
        Dent {
            at: Vec2::new(2.5, 1.2),
            along: Vec2::new(0.3, 0.5),
            slope: Vec2::ZERO,
            width: 0.3,
            depth: 0.3,
        },
    ];
    let base = ParaxialSettings {
        bend: -0.6,
        full: 1.5,
        loss: 0.1,
        margin: 0.7,
        step: 0.05,
        ..ParaxialSettings::new([16, 8], 0.25, 3.0)
    };
    let cases = [
        base.clone(),
        ParaxialSettings {
            open: [false, true],
            rest: 0.8,
            ..base.clone()
        },
        ParaxialSettings {
            size: [64, 1],
            full: f32::INFINITY,
            ..base
        },
    ];
    for settings in cases {
        let [wide, high] = settings.size;
        let numbers = noise(3, (2 * wide * high) as usize);
        let start: Vec<Complex> = numbers
            .chunks(2)
            .map(|c| Complex(1.0 + 0.4 * f64::from(c[0]), 0.4 * f64::from(c[1])))
            .collect();
        let place = |at: f64| (at / f64::from(settings.spacing)) as usize;
        let mut light = beam(&gpu, settings.clone(), |x, y| {
            let Complex(re, im) = start[place(x) + wide as usize * place(y)];
            [re, im]
        });
        light.set_dents(&dents);
        let ground: Vec<f32> = noise(4, (wide * high) as usize)
            .iter()
            .map(|part| 0.2 * part)
            .collect();
        submit(&gpu, |encoder| {
            light.encode_index(&gpu, encoder, &ground).expect("fits");
        });
        // Over the end of an upload.
        let steps = 70;
        run(&gpu, &mut light, steps);
        let own = plain(&settings, &dents, &ground, &start, steps);
        let flat = |values: &[Complex]| values.iter().flat_map(|v| [v.0, v.1]).collect::<Vec<_>>();
        let (off, most) = worst(&flat(&own), &flat(&field(&gpu, &light)));
        println!("{:?}: off by {off:.1e} of {most:.2}", settings.size);
        assert!(off < 4e-5 && most > 0.05);
        let moved = light.dents()[0].at - dents[0].at;
        assert!((moved - 3.5 * dents[0].slope).length() < 1e-5);
    }
}

/// How wide a beam gets doesn't depend on its profile, only on its power (Vlasov's theorem). A little
/// more than the critical power makes it collapse.
#[test]
fn strong_beams_pull_themselves_together() {
    let gpu = lavapipe();
    let (size, spacing) = (128, 1.0 / 6.0);
    let middle = f64::from(size) * spacing / 2.0;
    let [townes, gauss] = collapse(1.0, 1.0);
    // In this length a weak beam gets wider by the root of 2.
    let doubles = 0.5;
    let start = |part: f64| {
        let peak = libm::sqrt(part * townes / (PI / 2.0));
        move |x: f64, y: f64| {
            let square = libm::pow(x - middle, 2.0) + libm::pow(y - middle, 2.0);
            [peak * libm::exp(-square), 0.0]
        }
    };
    let settings = endless([size; 2], spacing as f32, 1.0);
    for part in [0.001, 0.5, 0.9] {
        let mut light = beam(&gpu, settings.clone(), start(part));
        let steps = (2.0 * doubles / f64::from(settings.step)).round() as u32;
        run(&gpu, &mut light, steps);
        let mut sums = [0.0; 2];
        for (i, bright) in bright(&gpu, &light).iter().enumerate() {
            let at = |i: usize| (i as f64 + 0.5) * spacing - middle;
            let (x, y) = (at(i % size as usize), at(i / size as usize));
            sums[0] += bright;
            sums[1] += bright * (x * x + y * y);
        }
        let width = libm::sqrt(2.0 * sums[1] / sums[0]);
        let expected = beam_width(1.0, 1.0, 1.0, part * townes, light.ahead());
        close(
            &format!("width with {part} of the power"),
            width,
            expected,
            2e-3,
        );
        let power = light.read_totals(&gpu).expect("read").power;
        close("power", power, part * townes, 1e-4);
    }
    // As much ahead as it needs with 4% more (Dawes and Marburger).
    for (part, collapses) in [(0.97, false), (1.04, true)] {
        let mut light = beam(&gpu, settings.clone(), start(part * gauss / townes));
        let first = light.read_totals(&gpu).expect("read").brightest;
        let steps = (3.9 * doubles / f64::from(settings.step)) as u32;
        let mut most = 0.0_f64;
        for _ in 0..10 {
            run(&gpu, &mut light, steps / 10);
            most = most.max(light.read_totals(&gpu).expect("read").brightest / first);
        }
        println!("{part} of the critical power: {most:.2} times as bright");
        assert_eq!(most > 4.0, collapses);
    }
}

/// Ripples in a fluid of light: long ones are sound, and short ones are free light.
#[test]
fn sound_has_bogoliubovs_speed() {
    let gpu = lavapipe();
    let (size, spacing) = ([128, 4], 0.5);
    let fluid = Fluid {
        wave: 1.0,
        bend: -1.0,
        bright: 1.0,
    };
    let modes = [1, 3, 7, 16];
    let ripple = |mode: u32| TAU * f64::from(mode) / 64.0;
    let settings = endless(size, spacing, -1.0);
    let mut light = beam(&gpu, settings, |x, _| {
        let each = modes.map(|mode| 1e-3 * libm::cos(ripple(mode) * x));
        [1.0 + each.iter().sum::<f64>(), 0.0]
    });
    let every = 4;
    let between = f64::from(every) * f64::from(light.settings().step);
    let mut heard = vec![vec![]; modes.len()];
    for _ in 0..60 {
        let bright = bright(&gpu, &light);
        for (mode, heard) in modes.iter().zip(&mut heard) {
            let each = (0..128).map(|x| {
                let at = (f64::from(x) + 0.5) * 0.5;
                bright[x as usize] * libm::cos(ripple(*mode) * at)
            });
            heard.push(each.sum::<f64>());
        }
        run(&gpu, &mut light, every);
    }
    for (mode, heard) in modes.iter().zip(heard) {
        // For anything that swings, a(t - dt) + a(t + dt) = 2 cos(w dt) a(t).
        let (mut top, mut below) = (0.0, 0.0);
        for three in heard.windows(3) {
            top += (three[0] + three[2]) * three[1];
            below += 2.0 * three[1] * three[1];
        }
        let turns = libm::acos(top / below) / between;
        let expected = fluid.ripple(ripple(*mode));
        let name = format!("ripple of {:.2} healing lengths", TAU / ripple(*mode));
        close(&name, turns, expected, 4e-3);
    }
}

/// A dark line keeps its shape, and moves with the slope that goes with its depth.
#[test]
fn dark_lines_keep_their_shape() {
    let gpu = lavapipe();
    let (cells, spacing) = (512, 0.25);
    let long = f64::from(cells) * spacing;
    let fluid = Fluid {
        wave: 1.0,
        bend: -1.0,
        bright: 1.0,
    };
    for slope in [0.0, 0.5, 0.8] {
        // Two, so that the ends of the grid fit together. They move away from each other.
        let exact = |x: f64, ahead: f64| {
            let one = fluid.dark_line(x - 0.6 * long - slope * ahead, slope);
            let two = fluid.dark_line(0.4 * long - slope * ahead - x, slope);
            Complex(one[0], one[1]) * Complex(two[0], two[1])
        };
        let settings = endless([cells, 1], spacing as f32, -1.0);
        let mut light = beam(&gpu, settings, |x, _| {
            let Complex(re, im) = exact(x, 0.0);
            [re, im]
        });
        run(&gpu, &mut light, 320);
        let turn = Complex::turned(-light.ahead());
        let mut off = 0.0_f64;
        for (i, value) in field(&gpu, &light).iter().enumerate() {
            let x = (i as f64 + 0.5) * spacing;
            off = off.max((*value - exact(x, light.ahead()) * turn).size());
        }
        let moved = slope * light.ahead();
        println!("slope {slope}: off by {off:.1e} after moving {moved:.1} healing lengths");
        assert!(off < 1e-3);
    }
}

/// Bends in a dark line grow until it breaks into vortices, but short ones don't.
#[test]
fn dark_lines_break_up() {
    let gpu = lavapipe();
    let (wide, spacing) = (128_u32, 0.25);
    let fluid = Fluid {
        wave: 1.0,
        bend: -1.0,
        bright: 1.0,
    };
    // The length of the lines, and how many bends there are in it. Both lines bend the same way.
    for (high, bends) in [(64_u32, 1.0), (32, 1.0), (32, 2.0)] {
        let [across, along] = [wide, high].map(|cells| f64::from(cells) * spacing);
        let ripple = TAU * bends / along;
        let settings = endless([wide, high], spacing as f32, -1.0);
        let mut light = beam(&gpu, settings, |x, y| {
            let x = x + 1e-4 * libm::cos(ripple * y);
            let one = fluid.dark_line(x - 0.25 * across, 0.0)[0];
            let two = fluid.dark_line(0.75 * across - x, 0.0)[0];
            [one * two, 0.0]
        });
        // How much of the bend there is in the light around the first line.
        let bend = |light: &Paraxial| {
            let values = field(&gpu, light);
            let mut sum = Complex(0.0, 0.0);
            for (i, value) in values.iter().enumerate() {
                let (x, y) = (i % wide as usize, i / wide as usize);
                let away = (x as f64 + 0.5) * spacing - 0.25 * across;
                let shape =
                    libm::exp(-away * away / 4.0) * libm::cos(ripple * (y as f64 + 0.5) * spacing);
                sum = sum + value.times(shape);
            }
            sum.size()
        };
        let step = f64::from(light.settings().step);
        run(&gpu, &mut light, (12.0 / step) as u32);
        let first = bend(&light);
        let steps = (10.0 / step) as u32;
        run(&gpu, &mut light, steps);
        let growth = libm::log(bend(&light) / first) / (f64::from(steps) * step);
        let expected = fluid.snake(ripple);
        println!("ripple {ripple:.3}: grows by {growth:.4}, and should by {expected:.4}");
        if expected > 0.0 {
            close("growth of bends", growth, expected, 0.02);
        } else {
            assert!(growth.abs() < 0.05);
        }
    }
}

/// Where the light turns around, near a place.
fn whirl(values: &[Complex], size: usize, spacing: f64, near: [f64; 2]) -> [f64; 2] {
    let cell = |at: f64| ((at / spacing - 0.5).floor() as usize).min(size - 2);
    let (x, y) = (cell(near[0]), cell(near[1]));
    let mut best = (f64::INFINITY, [0, 0]);
    for j in y.saturating_sub(6)..(y + 7).min(size - 1) {
        for i in x.saturating_sub(6)..(x + 7).min(size - 1) {
            let corners = [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)];
            let sum: f64 = corners
                .iter()
                .map(|(i, j)| values[i + size * j].size())
                .sum();
            if sum < best.0 {
                best = (sum, [i, j]);
            }
        }
    }
    // The field is almost flat there: a + b x + c y = 0.
    let [i, j] = best.1;
    let at = |i: usize, j: usize| values[i + size * j];
    let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
    let along = (b - a + d - c).times(0.5);
    let up = (c - a + d - b).times(0.5);
    let middle = (a + b + c + d).times(0.25);
    let below = along.0 * up.1 - along.1 * up.0;
    let dx = -(middle.0 * up.1 - middle.1 * up.0) / below;
    let dy = -(along.0 * middle.1 - along.1 * middle.0) / below;
    [
        (i as f64 + 1.0 + dx) * spacing,
        (j as f64 + 1.0 + dy) * spacing,
    ]
}

/// Two vortices side by side go straight on, and two that turn the same way go around each other,
/// almost as those without a width do. For the second ones, 8, 12 and 16 healing lengths apart, the
/// places are 0.59, 0.44 and 0.33 off.
#[test]
fn vortices_carry_each_other() {
    let gpu = lavapipe();
    let (cells, spacing) = (128, 0.5);
    let fluid = Fluid {
        wave: 1.0,
        bend: -1.0,
        bright: 1.0,
    };
    let whirls = |all: &[([f64; 2], f64)]| Whirls {
        size: [64.0; 2],
        all: all.to_vec(),
    };
    let cases = [
        (
            "two side by side",
            whirls(&[([20.0, 28.0], -1.0), ([20.0, 36.0], 1.0)]),
            40.0,
            0.05,
        ),
        (
            "two that go around each other",
            whirls(&[
                ([26.0, 32.0], 1.0),
                ([38.0, 32.0], 1.0),
                ([60.0, 0.5], -1.0),
                ([4.0, 63.5], -1.0),
            ]),
            135.0,
            0.5,
        ),
    ];
    for (name, start, ahead, limit) in cases {
        let settings = endless([cells; 2], spacing as f32, -1.0);
        let mut light = beam(&gpu, settings, |x, y| start.field(&fluid, [x, y]));
        let steps = (ahead / f64::from(light.settings().step)) as u32;
        let mut now = start.clone();
        for _ in 0..4 {
            run(&gpu, &mut light, steps / 4);
            let far = f64::from(steps / 4) * f64::from(light.settings().step);
            now = now.after(1.0, far, 40);
        }
        let values = field(&gpu, &light);
        for i in 0..2 {
            let expected = now.all[i].0;
            let got = whirl(&values, cells as usize, spacing, expected);
            let from = start.all[i].0;
            let gone = libm::hypot(expected[0] - from[0], expected[1] - from[1]);
            let off = libm::hypot(got[0] - expected[0], got[1] - expected[1]);
            println!("{name}: {gone:.2} gone, off by {off:.3}");
            assert!(off < limit, "{got:?} {expected:?}");
        }
        let totals = light.read_totals(&gpu).expect("read");
        let many = start.all.len() as u32 / 2;
        assert_eq!(totals.vortices, [many; 2]);
    }
}

/// Things that are slower than sound aren't held back, and faster ones make waves.
#[test]
fn slow_things_feel_no_drag() {
    let gpu = lavapipe();
    let fluid = Fluid {
        wave: 1.0,
        bend: -1.0,
        bright: 1.0,
    };
    let (width, depth) = (1.5, 0.02);
    let usual = fluid.drag(1.5, width, depth);
    for slope in [0.5, 0.8, 1.3, 1.5, 2.0] {
        let settings = endless([256, 128], 0.5, -1.0);
        let mut light = beam(&gpu, settings, |_, _| [1.0, 0.0]);
        light.set_dents(&[Dent {
            at: Vec2::new(20.0, 32.25),
            along: Vec2::ZERO,
            slope: Vec2::new(slope as f32, 0.0),
            width: width as f32,
            depth: -depth as f32,
        }]);
        // The waves of the start get weak slowly, and the drag swings around its mean.
        let step = f64::from(light.settings().step);
        run(&gpu, &mut light, (16.0 / step) as u32);
        let mut sum = 0.0;
        for _ in 0..14 {
            run(&gpu, &mut light, (2.0 / step) as u32);
            sum -= f64::from(light.read_totals(&gpu).expect("read").push.x) / 14.0;
        }
        let expected = fluid.drag(slope, width, depth);
        if expected == 0.0 {
            let part = sum / usual;
            println!("slope {slope}: {part:.4} of the drag at 1.5");
            assert!(part.abs() < 0.02);
        } else {
            close(&format!("drag with slope {slope}"), sum, expected, 0.05);
        }
    }
}

/// Light that falls over an edge and gets faster than its sound. The exact flow stays as it is, and
/// sound from behind the edge doesn't come back.
#[test]
fn sound_does_not_come_back_from_a_horizon() {
    let gpu = lavapipe();
    let (cells, spacing) = (2048, 0.25);
    let long = f64::from(cells) * spacing;
    let edge = 0.4 * long;
    let before = Fluid {
        wave: 1.0,
        bend: -1.0,
        bright: 1.0,
    };
    let fall = Waterfall { before, mach: 0.6 };
    let behind = [fall.slope_behind(), fall.behind().sound()];
    println!(
        "slope {:.2}, sound {:.2} behind the edge",
        behind[0], behind[1]
    );
    let settings = endless([cells, 1], spacing as f32, -1.0);
    let dent = Dent {
        at: Vec2::new((edge + 0.3 * long) as f32, 0.0),
        along: Vec2::new((0.3 * long) as f32, 0.0),
        slope: Vec2::ZERO,
        width: 0.02,
        depth: fall.depth() as f32,
    };
    let run_with = |hit: Option<f64>| {
        let mut light = beam(&gpu, settings.clone(), |x, _| {
            let [re, im] = fall.field(x - edge);
            // The beam ends softly on both sides, so that no waves come from there.
            let near = (x.min(long - x) - 70.0) / 25.0;
            let fade = 0.5 + 0.5 * libm::tanh(near);
            let more = hit.map_or(0.0, |at| {
                let part = (x - at) / 3.0;
                0.02 * libm::exp(-part * part)
            });
            [re, im].map(|part| part * fade * (1.0 + more))
        });
        light.set_dents(&[dent]);
        let steps = (12.0 / f64::from(settings.step)) as u32;
        run(&gpu, &mut light, steps);
        bright(&gpu, &light)
    };
    let quiet = run_with(None);
    // Only what is near: the ends of the grid don't fit together.
    let cell = |away: f64| ((edge + away) / spacing) as usize;
    let mut off = 0.0_f64;
    for (i, bright) in quiet.iter().enumerate().take(cell(30.0)).skip(cell(-30.0)) {
        let [re, im] = fall.field((i as f64 + 0.5) * spacing - edge);
        off = off.max((bright - re * re - im * im).abs());
    }
    println!("the flow changed by {off:.1e}");
    assert!(off < 2.5e-2);
    // The sound of a hit, before and behind the edge.
    let heard = |hit: f64| {
        let loud = run_with(Some(edge + hit));
        let each: Vec<f64> = loud
            .iter()
            .zip(&quiet)
            .map(|(a, b)| (a - b) * (a - b))
            .collect();
        let sum = |from: f64, to: f64| each[cell(from)..cell(to)].iter().sum::<f64>();
        let (left, right) = (sum(-60.0, -2.0), sum(2.0, 60.0));
        left / (left + right)
    };
    let (inside, outside) = (heard(8.0), heard(-12.0));
    println!("outside is {inside:.1e} of the sound from inside, {outside:.2} of that from outside");
    assert!(inside < 1e-3 && outside > 0.2);
}

/// How much smaller the error of a step gets with half the step.
#[test]
fn errors_shrink_as_they_should() {
    let gpu = lavapipe();
    let base = ParaxialSettings {
        loss: 0.2,
        ..endless([32, 32], 0.4, -1.0)
    };
    let dent = Dent {
        at: Vec2::new(5.0, 7.0),
        along: Vec2::ZERO,
        slope: Vec2::new(0.8, 0.3),
        width: 2.0,
        depth: -0.8,
    };
    let after = |steps: u32| {
        let settings = ParaxialSettings {
            step: 1.6 / steps as f32,
            ..base.clone()
        };
        let mut light = beam(&gpu, settings, |x, y| {
            let part = |at: f64| libm::sin(TAU * at / 12.8);
            [1.0 + 0.4 * part(x), 0.5 * part(y)]
        });
        light.set_dents(&[dent]);
        run(&gpu, &mut light, steps);
        field(&gpu, &light)
    };
    let all = [16, 32, 64].map(after);
    let off = |a: &[Complex], b: &[Complex]| {
        let each = a.iter().zip(b).map(|(a, b)| (*a - *b).size());
        each.fold(0.0, f64::max)
    };
    let (far, near) = (off(&all[0], &all[1]), off(&all[1], &all[2]));
    let order = libm::log2(far / near);
    println!("changes by {far:.1e} and then by {near:.1e} with half the step: order {order:.2}");
    assert!((order - 2.0).abs() < 0.15);
}

/// Without a loss, the power, the energy and the momentum stay.
#[test]
fn nothing_gets_lost() {
    let gpu = lavapipe();
    let settings = endless([64, 64], 0.4, -0.7);
    let long = 64.0 * 0.4;
    let mut light = beam(&gpu, settings.clone(), |x, y| {
        let (sin, cos) = libm::sincos(TAU * (x + 2.0 * y) / long);
        let more = 1.0 + 0.5 * libm::sin(TAU * y / long);
        [more * cos, sin + 0.3 * libm::cos(TAU * 3.0 * x / long)]
    });
    let dent = Dent {
        at: Vec2::new(9.0, 14.0),
        along: Vec2::new(2.0, 1.0),
        slope: Vec2::ZERO,
        width: 1.5,
        depth: 0.4,
    };
    light.set_dents(&[dent]);
    // A lens that is a wave in both directions.
    let lens: Vec<f32> = (0..64 * 64)
        .map(|i| {
            let part = |n: i32| libm::cosf(std::f32::consts::TAU * n as f32 / 64.0);
            0.15 * part(i % 64) * part(i / 64)
        })
        .collect();
    submit(&gpu, |encoder| {
        light.encode_index(&gpu, encoder, &lens).expect("fits");
    });
    // The square of the slope is taken from the waves.
    let energy = |light: &mut Paraxial| {
        let totals = light.read_totals(&gpu).expect("read");
        let values = field(&gpu, light);
        let (mut spread, mut momentum) = (0.0, 0.0);
        for line in 0..64 {
            for axis in 0..2 {
                let at = |i: usize| match axis {
                    0 => values[i + 64 * line],
                    _ => values[line + 64 * i],
                };
                for n in 0..64_usize {
                    let mut sum = Complex(0.0, 0.0);
                    for i in 0..64 {
                        let turns = (n * i % 64) as f64 / 64.0;
                        sum = sum + at(i) * Complex::turned(-TAU * turns);
                    }
                    let many = if n > 32 { n as f64 - 64.0 } else { n as f64 };
                    let wave = TAU * many / long;
                    let part = sum.size() * sum.size() / 64.0 * 0.16;
                    spread += wave * wave / 2.0 * part;
                    momentum += wave * part;
                }
            }
        }
        // Light with a longer way costs more, and the dent and the light change that.
        let energy = spread + 0.35 * totals.square - totals.held;
        [totals.power, energy, momentum]
    };
    let start = energy(&mut light);
    run(&gpu, &mut light, 200);
    let end = energy(&mut light);
    println!("power, energy and momentum: {start:.4?}, then {end:.4?}");
    for i in 0..2 {
        assert!((end[i] / start[i] - 1.0).abs() < 2e-4);
    }
    // The dent holds light back, so momentum only stays without one.
    let mut free = beam(&gpu, settings, |x, y| {
        let (sin, cos) = libm::sincos(TAU * (x + 2.0 * y) / long);
        let more = 1.0 + 0.5 * libm::sin(TAU * y / long);
        [more * cos, sin + 0.3 * libm::cos(TAU * 3.0 * x / long)]
    });
    let start = energy(&mut free)[2];
    run(&gpu, &mut free, 200);
    close("momentum", energy(&mut free)[2], start, 2e-4);
}

/// The slices are what the light looked like, and doing it again gives the same bits.
#[test]
fn slices_and_runs_repeat() {
    let gpu = lavapipe();
    let settings = endless([32, 16], 0.5, -1.0);
    let once = |parts: &[u32]| {
        let mut light = beam(&gpu, settings.clone(), |x, y| {
            [1.0 + 0.1 * libm::sin(x), 0.1 * libm::cos(2.0 * y)]
        });
        light.set_dents(&[Dent {
            at: Vec2::new(4.0, 4.0),
            along: Vec2::ZERO,
            slope: Vec2::new(0.5, 0.0),
            width: 1.0,
            depth: -0.5,
        }]);
        light.set_slices(&gpu, 5, 4, 2);
        let mut seen = vec![bright(&gpu, &light)];
        for steps in parts {
            run(&gpu, &mut light, *steps);
            if light.steps().is_multiple_of(5) {
                seen.push(bright(&gpu, &light));
            }
        }
        let slices = read(&gpu, light.slices(), 0, 4 * 16 * 8);
        (field(&gpu, &light), slices, seen)
    };
    let (light, slices, seen) = once(&[5, 5, 5]);
    for (slice, seen) in slices.chunks(16 * 8).zip(seen) {
        for (i, bright) in slice.iter().enumerate() {
            let first = 2 * (i % 16) + 64 * (i / 16);
            let mean = [0, 1, 32, 33].map(|j| seen[first + j]).iter().sum::<f64>() / 4.0;
            assert!((mean - bright).abs() < 1e-6, "{mean} {bright}");
        }
    }
    let again = once(&[5, 5, 5]);
    assert_eq!((&light, &slices), (&again.0, &again.1));
    // In other parts it is the same but for rounding.
    let other = once(&[2, 13]).0;
    let off = light.iter().zip(&other).map(|(a, b)| (*a - *b).size());
    let off = off.fold(0.0, f64::max);
    println!("in other parts, off by {off:.1e}");
    assert!(off < 1e-5);
}

#[test]
fn refuses_what_makes_no_sense() {
    let gpu = lavapipe();
    let good = ParaxialSettings::new([32, 16], 0.5, 1.0);
    let bad = [
        ParaxialSettings {
            size: [48, 16],
            ..good.clone()
        },
        ParaxialSettings {
            size: [1, 16],
            ..good.clone()
        },
        ParaxialSettings {
            spacing: 0.0,
            ..good.clone()
        },
        ParaxialSettings {
            bend: f32::NAN,
            ..good.clone()
        },
        ParaxialSettings {
            full: 0.0,
            ..good.clone()
        },
        ParaxialSettings {
            margin: 5.0,
            ..good.clone()
        },
        ParaxialSettings {
            rest: -1.0,
            ..good.clone()
        },
    ];
    for settings in bad {
        assert!(
            Paraxial::new(&gpu, settings.clone()).is_err(),
            "{settings:?}"
        );
    }
    let mut light = Paraxial::new(&gpu, good.clone()).expect("good settings");
    let other = ParaxialSettings { step: 0.5, ..good };
    assert!(matches!(
        light.set_settings(other),
        Err(FieldError::OtherSize)
    ));
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let few = light.encode_values(&gpu, &mut encoder, &[[0.0; 2]; 3]);
    assert!(matches!(few, Err(FieldError::OtherSize)));
    let few = light.encode_index(&gpu, &mut encoder, &[0.0; 3]);
    assert!(matches!(few, Err(FieldError::OtherSize)));
}
