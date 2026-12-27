//! Follows a ring that becomes turbulent and falls into a hole, with the setup and the measures of
//! Porth et al. (2019). `make plasma-accretion` runs it.
//!
//! `--cells 96,96,96` along the radius, along θ and around, `--until 10000`, `--spin 0.9375`,
//! `--seed 1`, `--simple` for the simple solver, `--curved` for curved slopes, `--strong` for a ring
//! with so much field that it holds the gas back, and `--turns FILE` to hold the lock of a file for
//! `--burst 16000` steps at a time, so that others can measure in between.

use std::fs::File;
use std::time::Duration;

use ferron_gpu::GpuContext;
use ferron_plasma::known::{Loops, Spread, Torus, noise};
use ferron_plasma::{Edge, Fall, Hole, Plasma, Settings, Slopes, Solver, Start, Steps};

/// Every one of so many steps is measured. 4096 of them are kept, which is enough for 80,000 steps.
const EVERY: u32 = 20;

struct Arguments(Vec<String>);

impl Arguments {
    fn has(&self, name: &str) -> bool {
        self.0.iter().any(|argument| argument == name)
    }

    fn text(&self, name: &str) -> Option<&str> {
        let at = self.0.iter().position(|argument| argument == name)?;
        self.0.get(at + 1).map(String::as_str)
    }

    fn number(&self, name: &str, otherwise: f64) -> f64 {
        self.text(name)
            .map_or(otherwise, |text| text.parse().expect("a number"))
    }
}

/// Mean and spread of a number while `from <= time`, with steps of different length.
fn mean(falls: &[Fall], from: f64, of: impl Fn(&Fall) -> f64) -> [f64; 2] {
    let some = || falls.iter().filter(|fall| fall.time >= from);
    let all: f64 = some().map(|fall| fall.step).sum();
    let mean = some().map(|fall| of(fall) * fall.step).sum::<f64>() / all;
    let square = |fall: &Fall| (of(fall) - mean) * (of(fall) - mean) * fall.step;
    [mean, libm::sqrt(some().map(square).sum::<f64>() / all)]
}

fn report(falls: &[Fall], from: f64, name: &str) {
    let [mass, a] = mean(falls, from, |fall| fall.mass);
    let [field, b] = mean(falls, from, Fall::magnetism);
    let [turn, c] = mean(falls, from, |fall| fall.momentum / fall.mass);
    let [gain, d] = mean(falls, from, Fall::efficiency);
    println!(
        "{name}: M {mass:.4} ± {a:.4}, Φ/√M {field:.3} ± {b:.3}, L/M {turn:.3} ± {c:.3}, \
         (M-E)/M {gain:.4} ± {d:.4}"
    );
}

fn main() {
    let arguments = Arguments(std::env::args().skip(1).collect());
    let strong = arguments.has("--strong");
    let spin = arguments.number("--spin", Torus::COMPARED.spin);
    let until = arguments.number("--until", 10_000.0);
    let seed = arguments.number("--seed", 1.0) as u32;
    // Steps before others get their turn.
    let burst = arguments.number("--burst", 16_000.0) as u32;
    assert!((50..=80_000).contains(&burst), "from 50 to 80000 steps");
    let cells: Vec<u32> = arguments
        .text("--cells")
        .unwrap_or("96,96,96")
        .split(',')
        .map(|part| part.parse().expect("three whole numbers"))
        .collect();
    let (ring, spread, outer) = if strong {
        let ring = Torus {
            spin,
            inner: 20.0,
            densest: 41.0,
            heat_ratio: 13.0 / 9.0,
        };
        (ring, Spread::Strong, 1000.0)
    } else {
        let ring = Torus {
            spin,
            ..Torus::COMPARED
        };
        (ring, Spread::Weak, 50.0)
    };
    let horizon = 1.0 + libm::sqrt(1.0 - spin * spin);
    let mut settings = Settings::hole(Hole {
        cells: [cells[0], cells[1], cells[2]],
        spin,
        inner: 0.89 * horizon,
        outer,
        squeeze: arguments.number("--squeeze", 0.3),
        beyond: Edge::Open,
    });
    settings.heat_ratio = ring.heat_ratio;
    if arguments.has("--simple") {
        settings.method.solver = Solver::Simple;
    }
    if arguments.has("--curved") {
        settings.method.slopes = Slopes::Curved;
        settings.method.steps = Steps::Three;
    }
    let loops = Loops::new(ring, spread, 100.0);
    let gas = |at: [f64; 3]| {
        let mut gas = ring.at(at[0], at[1]).unwrap_or_default();
        gas.pressure *= 1.0 + 0.04 * noise(at, seed);
        gas
    };
    let field = |at: [f64; 3]| loops.at(at);

    let gpu = GpuContext::new_headless(arguments.has("--software")).expect("there is a device");
    let turns = arguments
        .text("--turns")
        .map(|path| File::open(path).expect("the file is there"));
    let begin = Start::new(&gas).potential(&field);
    let mut plasma = Plasma::new(&gpu, settings, &begin).expect("the settings are fine");
    plasma.watch(&gpu, horizon, EVERY);
    plasma.stop_at(until);
    println!("{}, {settings:?}", gpu.adapter_info.name);
    let mut falls: Vec<Fall> = vec![];
    let mut time = 0.0;
    while time < until * (1.0 - 1e-6) {
        if let Some(turns) = &turns {
            turns.lock().expect("the lock works");
        }
        for _ in 0..burst / 50 {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            plasma.encode(&gpu, &mut encoder, 50);
            gpu.queue.submit(Some(encoder.finish()));
            gpu.wait_idle().expect("the device works");
        }
        if let Some(turns) = &turns {
            turns.unlock().expect("the lock works");
            std::thread::sleep(Duration::from_secs(1));
        }
        let before = time;
        time = plasma.read_progress(&gpu).expect("the device works").time;
        let new = plasma.read_falls(&gpu).expect("the device works");
        falls.extend(new.iter().filter(|fall| fall.time > before));
        report(&falls, before, &format!("{before:.0} to {time:.0}"));
        assert!(falls.iter().all(|fall| fall.mass.is_finite()), "no number");
    }
    let totals = plasma.read_totals(&gpu).expect("the device works");
    println!("{} steps, {totals:?}", plasma.steps());
    report(&falls, 0.5 * until, "second half");
}
