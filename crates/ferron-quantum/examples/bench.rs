//! How the methods on the CPU compare with simpler ones, and how long they take: chances of an
//! optical table, steps of a matter wave, the pull of a nucleus, light with an atom, and two
//! particles that are entangled.
//! `make quantum-bench` runs it. It needs no graphics card.

use std::f64::consts::TAU;
use std::hint::black_box;
use std::time::Instant;

use ferron_core::Rng;
use ferron_quantum::{
    AtomSettings, Complex, Light, LightState, Mixture, PlainWave, Run, Splitting, Table,
    WaveSettings, bell, bomb, boson_sampler, delayed_choice, dip, eraser, fraction, ghz,
    lowest_energy, many_bombs, nuclei, one_photon, permanent, schmidt_number, slow_permanent,
    teleport,
};

fn main() {
    permanents();
    tables();
    splittings();
    differences();
    pull();
    master();
    runs();
    wigner();
    two();
}

/// Milliseconds that some work takes: the median of a few times.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn milliseconds(times: usize, mut work: impl FnMut()) -> f64 {
    let mut samples: Vec<f64> = (0..times)
        .map(|_| {
            let start = Instant::now();
            work();
            start.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    samples[times / 2]
}

fn permanents() {
    println!("Permanents of random numbers, in milliseconds:\n");
    println!("| Photons | Glynn with Gray's code | Sum over all orders | Relative difference |");
    println!("|--:|--:|--:|--:|");
    let mut rng = Rng::new(1, 0);
    for n in [4, 7, 10, 16, 20] {
        let matrix: Vec<Complex> = (0..n * n)
            .map(|_| Complex::new(fraction(&mut rng) - 0.5, fraction(&mut rng) - 0.5))
            .collect();
        // Short work is done many times.
        let many = (1_u32 << (20_usize.saturating_sub(n)).min(12)).max(1);
        let fast = milliseconds(5, || {
            for _ in 0..many {
                black_box(permanent(black_box(&matrix), n));
            }
        }) / f64::from(many);
        if n > 10 {
            println!("| {n} | {fast:.5} | | |");
            continue;
        }
        let slow = milliseconds(3, || {
            black_box(slow_permanent(black_box(&matrix), n));
        });
        let [a, b] = [permanent(&matrix, n), slow_permanent(&matrix, n)];
        let off = (a - b).size() / b.size();
        println!("| {n} | {fast:.5} | {slow:.5} | {off:.1e} |");
    }
}

fn tables() {
    println!("\nReady-made tables: all chances from scratch, and drawing from them:\n");
    println!("| Table | Parts | Chances, ms | Millions of pulses in a second |");
    println!("|---|--:|--:|--:|");
    let all: [(&str, Table); 10] = [
        ("One photon", one_photon()),
        ("Delayed choice", delayed_choice()),
        ("Eraser", eraser()),
        ("Two photons meet", dip()),
        ("Bell's test", bell()),
        ("Bomb", bomb()),
        ("Six bombs in a row", many_bombs(6)),
        ("Three photons", ghz()),
        ("Teleportation", teleport(30.0)),
        ("Boson sampler", boson_sampler()),
    ];
    let mut rng = Rng::new(2, 0);
    for (name, table) in all {
        let taken = milliseconds(5, || {
            black_box(table.chances().expect("ready-made tables work"));
        });
        let chances = table.chances().expect("ready-made tables work");
        let draws = 200_000;
        let drawn = milliseconds(3, || {
            for _ in 0..draws {
                black_box(chances.draw(&mut rng));
            }
        });
        println!(
            "| {name} | {} | {taken:.3} | {:.1} |",
            table.parts.len(),
            f64::from(draws) / drawn / 1000.0
        );
    }
}

/// A packet at a place with a momentum.
fn packet(at: [f64; 2], wide: f64, momentum: [f64; 2]) -> impl Fn([f64; 3]) -> Complex {
    move |place| {
        let [mut square, mut turn] = [0.0; 2];
        for axis in 0..2 {
            let away = place[axis] - at[axis];
            square += away * away;
            turn += momentum[axis] * away;
        }
        Complex::turned(libm::exp(-square / (4.0 * wide * wide)), turn)
    }
}

/// How far two states are from each other.
fn distance(a: &[Complex], b: &[Complex], volume: f64) -> f64 {
    let sum: f64 = a.iter().zip(b).map(|(a, b)| (*a - *b).power()).sum();
    libm::sqrt(sum * volume)
}

const ALL: [Splitting; 4] = [
    Splitting::Strang,
    Splitting::Yoshida,
    Splitting::BlanesMoan,
    Splitting::Chin,
];

/// How many motions a step has. Each takes a transform there and back, which is most of the work.
fn motions(splitting: Splitting) -> u32 {
    match splitting {
        Splitting::Strang => 1,
        Splitting::Yoshida => 3,
        Splitting::BlanesMoan => 6,
        Splitting::Chin => 2,
    }
}

fn splittings() {
    println!("\nA packet swings in a bowl that isn't round (time 6). Error for equal work:\n");
    let counts = [96, 192, 384, 768, 1536];
    print!("| Step |");
    counts.iter().for_each(|n| print!(" {n} motions |"));
    println!("\n|---|{}", "--:|".repeat(counts.len()));
    let settings = WaveSettings::new([64, 64, 1], 0.25);
    let bowl =
        |[x, y, _]: [f64; 3]| 0.5 * (x * x + 1.5 * y * y) + 0.05 * x * x * y + 0.02 * x * x * x * x;
    let swing = |splitting: Splitting, count: u32| -> Vec<Complex> {
        let mut settings = settings.clone();
        settings.splitting = splitting;
        let steps = count / motions(splitting);
        settings.time_step = 6.0 / f64::from(steps);
        let field = settings.sample(packet([1.5, -1.0], 0.7, [0.0, 1.0]));
        let potential = settings.sample(bowl);
        let mut wave = PlainWave::new(settings, field, potential).expect("it makes sense");
        wave.step(steps);
        wave.field().to_vec()
    };
    let exact = swing(Splitting::BlanesMoan, 9216);
    for splitting in ALL {
        print!("| {splitting:?} |");
        for count in counts {
            let error = distance(&swing(splitting, count), &exact, settings.volume());
            print!(" {error:.1e} |");
        }
        println!();
    }
}

/// A free packet on a line after a while, by formula.
fn flown(x: f64, wide: f64, speed: f64, time: f64) -> Complex {
    // exp(-(x - vt)^2 / (4 w (w + it / 2w))) / sqrt(1 + it / 2w^2), and the phase of the wave.
    let grown = Complex::new(1.0, time / (2.0 * wide * wide));
    let away = x - speed * time;
    let over = 1.0 / grown.power();
    let part = away * away / (4.0 * wide * wide) * over;
    let size = libm::exp(-part * grown.re) / libm::pow(grown.power(), 0.25);
    let turn = part * grown.im - 0.5 * grown.angle() + speed * x - 0.5 * speed * speed * time;
    Complex::turned(size / libm::pow(TAU * wide * wide, 0.25), turn)
}

/// Differences between neighbours, a leap at a time (Askar and Cakmak, 1978): the simple way.
fn leaps(cells: usize, long: f64, start: impl Fn(f64, f64) -> Complex, time: f64) -> Vec<Complex> {
    let spacing = long / cells as f64;
    // At most 1 / (2 / spacing^2) for the fastest wave on the grid.
    let steps = libm::ceil(time / (0.45 * spacing * spacing)) as usize;
    let dt = time / steps as f64;
    let at = |cell: usize| (cell as f64 + 0.5) * spacing - 0.5 * long;
    let mut old: Vec<Complex> = (0..cells).map(|i| start(at(i), 0.0)).collect();
    let mut now: Vec<Complex> = (0..cells).map(|i| start(at(i), dt)).collect();
    let by = dt / (spacing * spacing);
    for _ in 1..steps {
        for i in 0..cells {
            let [left, right] = [now[(i + cells - 1) % cells], now[(i + 1) % cells]];
            let bend = left + right - now[i] * 2.0;
            old[i] += Complex::new(-bend.im, bend.re) * by;
        }
        std::mem::swap(&mut old, &mut now);
    }
    now
}

fn differences() {
    println!("\nA free packet flies 15 wavelengths along a line, against its formula:\n");
    println!("| Method | Cells for each wavelength | Error | ms |");
    println!("|---|--:|--:|--:|");
    let [long, wide, speed] = [256.0, 4.0, TAU / 4.0];
    let time = 60.0 / speed;
    let start = |x: f64, time: f64| flown(x + 30.0, wide, speed, time);
    let report = |name: &str, cells: usize, found: &[Complex], taken: f64| {
        let spacing = long / cells as f64;
        let exact: Vec<Complex> = (0..cells)
            .map(|i| start((i as f64 + 0.5) * spacing - 0.5 * long, time))
            .collect();
        let error = distance(found, &exact, spacing);
        let each = 4.0 / spacing;
        println!("| {name} | {each:.0} | {error:.1e} | {taken:.3} |");
    };
    for cells in [1024, 2048, 4096, 8192] {
        let mut found = vec![];
        let taken = milliseconds(1, || found = leaps(cells, long, start, time));
        report("Differences between neighbours", cells, &found, taken);
    }
    for cells in [256_u32, 512] {
        let mut settings = WaveSettings::new([cells, 1, 1], long / f64::from(cells));
        // Without a potential one step is enough. These are as many as a scene would take.
        settings.time_step = time / 100.0;
        let field = settings.sample(|[x, _, _]| start(x, 0.0));
        let empty = vec![0.0; cells as usize];
        let fresh = PlainWave::new(settings, field, empty).expect("it makes sense");
        let mut wave = fresh.clone();
        let taken = milliseconds(5, || {
            wave = fresh.clone();
            wave.step(100);
        });
        report("Split steps", cells as usize, wave.field(), taken);
    }
}

/// The pull as Feng, Chan and Tew (2026) sample it: its mean over the sharpest packet that the
/// waves of the grid can make in each cell.
fn over_waves(settings: &WaveSettings) -> Vec<f64> {
    let highest = TAU / settings.spacing;
    let half = settings.size[0] as usize / 2;
    let mut sums = vec![0.0; settings.cells()];
    // 1 / r is a sum of bell curves of all widths, and the mean of each is a product over the axes.
    for step in -60..=32 {
        let narrow = libm::exp(0.2 * f64::from(step));
        // The packet's chance has waves up to twice those of the grid, fewer and fewer.
        let end = highest.min(12.0 * narrow);
        let means: Vec<f64> = (0..half)
            .map(|cell| {
                let x = (cell as f64 + 0.5) * settings.spacing;
                let waves = (0..400).map(|i| (f64::from(i) + 0.5) / 400.0 * end);
                let parts = waves.map(|k| {
                    let bell = libm::exp(-k * k / (4.0 * narrow * narrow));
                    (1.0 - k / highest) * bell * libm::cos(k * x)
                });
                parts.sum::<f64>() * end / 400.0 / libm::sqrt(0.5 * TAU) / narrow
            })
            .collect();
        for (cell, sum) in sums.iter_mut().enumerate() {
            let place = settings.place(cell);
            let along = |axis: usize| means[(place[axis].abs() / settings.spacing) as usize];
            let mean = along(0) * along(1) * along(2);
            *sum -= 0.2 * narrow * mean * 2.0 / libm::sqrt(0.5 * TAU);
        }
    }
    sums
}

/// A potential in each cell of a grid.
type Sampled<'a> = &'a dyn Fn(&WaveSettings) -> Vec<f64>;

fn pull() {
    println!("\nThe lowest level of hydrogen in 3D, which is -0.5, by how the pull is sampled:\n");
    let spacings = [0.6, 0.5, 0.4];
    print!("| Potential |");
    spacings.iter().for_each(|h| print!(" spacing {h} |"));
    println!("\n|---|{}", "--:|".repeat(spacings.len()));
    let energy = |spacing: f64, potential: Sampled| {
        let mut settings = WaveSettings::new([32; 3], spacing);
        settings.time_step = 0.05;
        let state = |[x, y, z]: [f64; 3]| libm::exp(-libm::sqrt(x * x + y * y + z * z));
        let potential = potential(&settings);
        let start = |field| {
            PlainWave::new(settings.clone(), field, potential.clone()).expect("it makes sense")
        };
        let mean = |wave: &PlainWave| wave.totals().kinetic + wave.totals().potential;
        // The grid's own lowest state isn't quite this one. Each level turns at its own speed, so
        // adding up the state over some time, turned back, leaves only the one that was asked for.
        let mut wave = start(settings.sample(|at| state(at).into()));
        let level = mean(&wave);
        let mut sum = vec![Complex::ZERO; settings.cells()];
        for step in 0..800 {
            let window = 1.0 - libm::cos(TAU * (f64::from(step) + 0.5) / 800.0);
            let back = Complex::turned(window, level * wave.time());
            for (sum, value) in sum.iter_mut().zip(wave.field()) {
                *sum += *value * back;
            }
            wave.step(1);
        }
        mean(&start(sum))
    };
    let far = |[x, y, z]: [f64; 3]| libm::sqrt(x * x + y * y + z * z);
    let point = |settings: &WaveSettings| settings.sample(|at| -1.0 / far(at));
    let mean = |settings: &WaveSettings| {
        let h = settings.spacing;
        settings.sample(|at| {
            // Close to the nucleus the mean over 10 points along each axis.
            if far(at) > 4.0 * h {
                return -1.0 / far(at);
            }
            let mut sum = 0.0;
            for part in 0..1000 {
                let within = |digit: i32| (f64::from(digit) + 0.5) / 10.0 - 0.5;
                let [a, b, c] = [part % 10, part / 10 % 10, part / 100].map(within);
                sum -= 1.0 / far([at[0] + a * h, at[1] + b * h, at[2] + c * h]);
            }
            sum / 1000.0
        })
    };
    let known = |settings: &WaveSettings| nuclei(settings, &[(1.0, [0; 3])]);
    let ways: [(&str, Sampled); 4] = [
        ("In the middle of each cell", &point),
        ("Mean over each cell", &mean),
        ("Mean over the grid's waves", &over_waves),
        ("From the lowest state", &known),
    ];
    for (name, way) in ways {
        print!("| {name} |");
        for spacing in spacings {
            print!(" {:.4} |", energy(spacing, way));
        }
        println!();
    }
    println!("\nBy formula {}.", lowest_energy(3, 1.0, 1.0));
}

/// What the world does to an atom with light: the numbers of the equation, written out.
struct Equation {
    settings: AtomSettings,
    roots: Vec<f64>,
}

impl Equation {
    fn new(settings: AtomSettings) -> Self {
        Self {
            roots: (0..=settings.levels)
                .map(|n| libm::sqrt(n as f64))
                .collect(),
            settings,
        }
    }

    /// How fast each number of the density matrix changes. The states are `2 n + atom`.
    fn slope(&self, rho: &[Complex], out: &mut [Complex]) {
        let AtomSettings {
            levels,
            coupling,
            leak,
            decay,
            ..
        } = self.settings;
        let size = 2 * levels;
        let state = |n: usize, atom: usize| 2 * n + atom;
        for (row, line) in out.chunks_exact_mut(size).enumerate() {
            let [n, a] = [row / 2, row % 2];
            // The state that the atom and light swing to from here, and how fast.
            let swing = |n: usize, a: usize| match a {
                0 if n > 0 => Some((state(n - 1, 1), coupling * self.roots[n])),
                1 if n + 1 < levels => Some((state(n + 1, 0), coupling * self.roots[n + 1])),
                _ => None,
            };
            let from = swing(n, a);
            let fade = |n: usize, a: usize| 0.5 * (leak * n as f64 + decay * a as f64);
            for (column, value) in line.iter_mut().enumerate() {
                let [m, b] = [column / 2, column % 2];
                let mut sum = rho[row * size + column] * -(fade(n, a) + fade(m, b));
                if let Some((other, speed)) = from {
                    let by = rho[other * size + column] * speed;
                    sum += Complex::new(by.im, -by.re);
                }
                if let Some((other, speed)) = swing(m, b) {
                    let by = rho[row * size + other] * speed;
                    sum += Complex::new(-by.im, by.re);
                }
                if n + 1 < levels && m + 1 < levels {
                    let more = rho[state(n + 1, a) * size + state(m + 1, b)];
                    sum += more * (leak * self.roots[n + 1] * self.roots[m + 1]);
                }
                if a == 0 && b == 0 {
                    sum += rho[state(n, 1) * size + state(m, 1)] * decay;
                }
                *value = sum;
            }
        }
    }

    /// Steps after Runge and Kutta, of fourth order.
    fn go(&self, rho: &mut [Complex], time_step: f64, steps: usize) {
        let empty = || vec![Complex::ZERO; rho.len()];
        let mut slopes = [empty(), empty(), empty(), empty()];
        let mut there = empty();
        for _ in 0..steps {
            for stage in 0..4 {
                let by = [0.0, 0.5, 0.5, 1.0][stage] * time_step;
                there.copy_from_slice(rho);
                if stage > 0 {
                    for (value, slope) in there.iter_mut().zip(&slopes[stage - 1]) {
                        *value += *slope * by;
                    }
                }
                self.slope(&there, &mut slopes[stage]);
            }
            for (stage, share) in [1.0, 2.0, 2.0, 1.0].into_iter().enumerate() {
                for (value, slope) in rho.iter_mut().zip(&slopes[stage]) {
                    *value += *slope * (share * time_step / 6.0);
                }
            }
        }
    }
}

const EXCITED: [Complex; 2] = [Complex::ZERO, Complex::ONE];

/// What a program would ask for: how excited the atom is, and how much light there is.
fn far_off([excited, photons]: [f64; 2], exact: [f64; 2]) -> f64 {
    (excited - exact[0])
        .abs()
        .max((photons - exact[1]).abs() / exact[1])
}

fn master() {
    println!("\nAn atom in light of 16 photons that leaks out, for a time of 5:\n");
    println!("| Method | Steps | Error | ms |");
    println!("|---|--:|--:|--:|");
    let light = LightState::Laser(Complex::new(4.0, 0.0));
    let levels = 48;
    let with = |steps: u32| {
        let mut settings = AtomSettings::new(levels, 1.0, 5.0 / f64::from(steps));
        settings.leak = 0.1;
        settings.decay = 0.05;
        settings
    };
    let written_out = |steps: u32| {
        let settings = with(steps);
        let one = light.parts(levels).remove(0).1;
        let size = 2 * levels;
        let mut rho = vec![Complex::ZERO; size * size];
        for (n, a) in one.iter().enumerate() {
            for (m, b) in one.iter().enumerate() {
                rho[(2 * n + 1) * size + 2 * m + 1] = *a * b.conj();
            }
        }
        Equation::new(settings).go(&mut rho, settings.time_step, steps as usize);
        let of = |state: usize| rho[state * size + state].re;
        let excited = (0..levels).map(|n| of(2 * n + 1)).sum();
        let photons = (0..size).map(|state| (state / 2) as f64 * of(state)).sum();
        [excited, photons]
    };
    let split = |steps: u32| {
        let mut mixture = Mixture::new(with(steps), light, EXCITED).expect("it makes sense");
        mixture.advance(steps as usize);
        let facts = mixture.facts();
        [facts.excited, facts.photons]
    };
    let exact = written_out(4000);
    for steps in [25, 50, 100, 200, 400] {
        let mut found = [0.0; 2];
        let taken = milliseconds(3, || found = split(steps));
        println!(
            "| Exact parts in turn | {steps} | {:.1e} | {taken:.2} |",
            far_off(found, exact)
        );
    }
    for steps in [25, 50, 75, 100, 200, 400] {
        let mut found = [0.0; 2];
        let taken = milliseconds(3, || found = written_out(steps));
        let error = far_off(found, exact);
        if error < 10.0 {
            println!("| Runge and Kutta | {steps} | {error:.1e} | {taken:.2} |");
        } else {
            println!("| Runge and Kutta | {steps} | grows without end | {taken:.2} |");
        }
    }
}

fn runs() {
    println!("\nOne step of an atom with light, in microseconds:\n");
    println!("| Room for photons | All runs at once | A single run |");
    println!("|--:|--:|--:|");
    let light = LightState::Laser(Complex::new(2.0, 0.0));
    for levels in [16, 32, 64, 128] {
        let mut settings = AtomSettings::new(levels, 1.0, 0.02);
        settings.leak = 0.1;
        settings.decay = 0.05;
        let mut mixture = Mixture::new(settings, light, EXCITED).expect("it makes sense");
        let all = milliseconds(5, || mixture.advance(20)) / 20.0;
        let mut rng = Rng::new(3, 0);
        let mut run = Run::new(settings, light, EXCITED, &mut rng).expect("it makes sense");
        let one = milliseconds(5, || {
            for _ in 0..1000 {
                black_box(run.advance(&mut rng));
            }
        }) / 1000.0;
        println!("| {levels} | {:.1} | {:.2} |", all * 1000.0, one * 1000.0);
    }
}

fn wigner() {
    println!("\nWigner's function of a cat of 9 photons, in milliseconds:\n");
    println!("| Room for photons | Picture | Transforms |");
    println!("|--:|--:|--:|");
    for (levels, cells) in [(32, 128), (32, 256), (64, 256)] {
        let state = LightState::Cat {
            middle: Complex::new(3.0, 0.0),
            phase: 0.0,
        };
        let light = Light::new(levels, state);
        let taken = milliseconds(5, || {
            black_box(light.wigner(cells));
        });
        println!("| {levels} | {cells} x {cells} | {taken:.2} |");
    }
}

fn two() {
    println!("\nThe states of each of two entangled particles, in milliseconds:\n");
    println!("| Places for each | A count | States |\n|--:|--:|--:|");
    for places in [128, 256, 512] {
        // Two that have met, and have changed sides or not.
        let at = |cell: usize| 64.0 * ((cell as f64 + 0.5) / places as f64 - 0.5);
        let one = |x: f64, y: f64| {
            let [u, v] = [(x + 12.0) / 2.2, (y - 12.0) / 2.2];
            Complex::turned(libm::exp(-0.25 * (u * u + v * v)), 4.0 * (x - y))
        };
        let field: Vec<Complex> = (0..places * places)
            .map(|cell| {
                let [x, y] = [at(cell % places), at(cell / places)];
                one(x, y) + one(y, x)
            })
            .collect();
        let states = schmidt_number(&field, places);
        let time = milliseconds(9, || {
            black_box(schmidt_number(black_box(&field), places));
        });
        println!("| {places} | {time:.2} | {states:.6} |");
    }
}
