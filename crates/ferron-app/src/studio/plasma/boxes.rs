//! Gas in flat space: how each scene begins, and what is measured in it.

use std::f64::consts::{PI, TAU};

use anyhow::Result;
use ferron_gpu::GpuContext;
use ferron_plasma::known::{disk_growth, noise};
use ferron_plasma::{Edge, Plasma, Settings, Shear, Start, State, Totals};

use super::run::{Run, method};
use super::story::{Curve, Plots, slope};
use super::{Choices, Fact, KNOWN, MEASURED};

const WRAP: [Edge; 2] = [Edge::Wrap; 2];
const OPEN: [Edge; 2] = [Edge::Open; 2];

/// The size of the scenes, with the longest side along x.
pub const JET: [f32; 3] = [30.0, 12.0, 0.0];
pub const JET_3D: [f32; 3] = [27.0, 9.0, 9.0];
pub const ISLANDS: [f32; 3] = [2.0, 1.0, 0.0];
pub const ARCH: [f32; 3] = [3.0, 2.0, 2.0];

/// Cells of the same width in a box of this size, `n` along x.
fn cells(n: u32, size: [f32; 3]) -> ([u32; 3], f64) {
    let spacing = f64::from(size[0]) / f64::from(n);
    let count = |long: f32| (libm::round(f64::from(long) / spacing) as u32).max(1);
    ([n, count(size[1]), count(size[2])], spacing)
}

fn knob(now: &Choices, index: usize) -> f64 {
    now.knobs[index].into()
}

/// The vortices of Orszag and Tang (1979).
pub fn vortices(gpu: &GpuContext, now: &Choices) -> Result<Plasma> {
    let [strong, fast] = [0, 1].map(|index| knob(now, index));
    let gas = |[x, y, _]: [f64; 3]| State {
        density: 25.0 / (36.0 * PI),
        pressure: 5.0 / (12.0 * PI),
        speed: [-fast * libm::sin(TAU * y), fast * libm::sin(TAU * x), 0.0],
        ..State::default()
    };
    let strong = strong / libm::sqrt(4.0 * PI);
    let twist = |[x, y, _]: [f64; 3]| {
        let around = libm::cos(2.0 * TAU * x) / (2.0 * TAU) + libm::cos(TAU * y) / TAU;
        [0.0, 0.0, strong * around]
    };
    let mut settings = Settings::slow([now.cells, now.cells, 1], 1.0 / f64::from(now.cells));
    settings.method = method(now);
    let start = Start::new(&gas).potential(&twist);
    Ok(Plasma::new(gpu, settings, &start)?)
}

/// A heavy disk that turns in a field (Balsara and Spicer 1999).
pub fn rotor(gpu: &GpuContext, now: &Choices) -> Result<Plasma> {
    let [strong, fast, heavy] = [0, 1, 2].map(|index| knob(now, index));
    let (radius, rim) = (0.1, 0.115);
    let gas = |[x, y, _]: [f64; 3]| {
        let (x, y) = (x - 0.5, y - 0.5);
        let r = libm::hypot(x, y);
        let share = ((rim - r) / (rim - radius)).clamp(0.0, 1.0);
        let turn = fast * share / r.max(radius);
        State {
            density: 1.0 + (heavy - 1.0) * share,
            pressure: 1.0,
            speed: [-turn * y, turn * x, 0.0],
            ..State::default()
        }
    };
    let mut settings = Settings::slow([now.cells, now.cells, 1], 1.0 / f64::from(now.cells))
        .between([OPEN, OPEN, WRAP]);
    settings.heat_ratio = 1.4;
    settings.method = method(now);
    let start = Start::new(&gas).field([strong / libm::sqrt(4.0 * PI), 0.0, 0.0]);
    Ok(Plasma::new(gpu, settings, &start)?)
}

/// Hot gas in a ball of radius 0.1, in a field that points up and to the right.
fn blast(gpu: &GpuContext, now: &Choices, deep: bool) -> Result<Plasma> {
    let [strong, hot] = [0, 1].map(|index| knob(now, index));
    let n = now.cells;
    let depth = if deep { 0.5 } else { 0.0 };
    let gas = |[x, y, z]: [f64; 3]| {
        let z = if deep { z - depth } else { 0.0 };
        let r = libm::hypot(libm::hypot(x - 0.5, y - 0.5), z);
        State {
            density: 1.0,
            pressure: if r < 0.1 { 0.1 * hot } else { 0.1 },
            ..State::default()
        }
    };
    let settings = Settings::slow([n, n, if deep { n } else { 1 }], 1.0 / f64::from(n));
    let mut settings = settings.between([OPEN, OPEN, if deep { OPEN } else { WRAP }]);
    settings.method = method(now);
    let part = strong / libm::sqrt(2.0);
    let start = Start::new(&gas).field([part, part, 0.0]);
    Ok(Plasma::new(gpu, settings, &start)?)
}

pub fn blast_flat(gpu: &GpuContext, now: &Choices) -> Result<Plasma> {
    blast(gpu, now, false)
}

pub fn blast_deep(gpu: &GpuContext, now: &Choices) -> Result<Plasma> {
    blast(gpu, now, true)
}

/// Pressure of the gas around a jet and in it. Its density is 1 outside.
const JET_PRESSURE: f64 = 0.01;

/// Gas that is about as fast as light and comes through a round hole of radius 1 into gas at rest,
/// with a field along its way.
fn jet(gpu: &GpuContext, now: &Choices, size: [f32; 3]) -> Result<Plasma> {
    let [strong, gamma, thin] = [0, 1, 2].map(|index| knob(now, index));
    let (cells, spacing) = cells(now.cells, size);
    let deep = cells[2] > 1;
    let middle = [1, 2].map(|axis| 0.5 * f64::from(cells[axis]) * spacing);
    let fast = libm::sqrt(gamma * gamma - 1.0);
    let seed = now.seed;
    let gas = |[x, y, z]: [f64; 3]| {
        let z = if deep { z - middle[1] } else { 0.0 };
        let r = libm::hypot(y - middle[0], z);
        let inside = x < 0.0 && r < 1.0;
        State {
            density: if inside {
                thin
            } else {
                // Not quite even, so that the jet can bend.
                1.0 + 0.1 * noise([x, y, z], seed)
            },
            pressure: JET_PRESSURE,
            speed: [if inside { fast } else { 0.0 }, 0.0, 0.0],
            ..State::default()
        }
    };
    let ends = [Edge::Held, Edge::Open];
    let mut settings =
        Settings::fast(cells, spacing).between([ends, OPEN, if deep { OPEN } else { WRAP }]);
    settings.method = method(now);
    settings.fastest = 100.0;
    let start = Start::new(&gas).field([strong * libm::sqrt(2.0 * JET_PRESSURE), 0.0, 0.0]);
    Ok(Plasma::new(gpu, settings, &start)?)
}

pub fn jet_flat(gpu: &GpuContext, now: &Choices) -> Result<Plasma> {
    jet(gpu, now, JET)
}

pub fn jet_deep(gpu: &GpuContext, now: &Choices) -> Result<Plasma> {
    jet(gpu, now, JET_3D)
}

/// How far a jet has come, as a part of the length of the box.
pub fn head(row: &[State<f32>]) -> f64 {
    let pushed = |gas: &State<f32>| f64::from(gas.pressure) > 3.0 * JET_PRESSURE;
    let last = row.iter().rposition(pushed).map_or(0, |last| last + 1);
    last as f64 / row.len() as f64
}

/// How fast the head of a jet goes if nothing gets out of its way: both sides push it with the same
/// force (Martí et al. 1997). A field along the way pulls as much as it weighs, so it changes
/// nothing.
fn head_speed(now: &Choices, heat_ratio: f64) -> f64 {
    let [gamma, thin] = [1, 2].map(|index| knob(now, index));
    let heavy = |density: f64| density + heat_ratio / (heat_ratio - 1.0) * JET_PRESSURE;
    let ratio = libm::sqrt(heavy(thin) / heavy(1.0)) * gamma;
    libm::sqrt(1.0 - 1.0 / (gamma * gamma)) * ratio / (1.0 + ratio)
}

/// Half of the width of the sheet between two fields that point against each other.
const SHEET: f64 = 0.02;

/// How fast the field slips through the gas there.
fn resistance(now: &Choices) -> f64 {
    1e-4 * knob(now, 0)
}

/// Two fields that point against each other, and gas that lets them slip.
pub fn islands(gpu: &GpuContext, now: &Choices) -> Result<Plasma> {
    let (cells, spacing) = cells(now.cells, ISLANDS);
    let gas = |[_, y, _]: [f64; 3]| {
        let field = libm::tanh((y - 0.5) / SHEET);
        State {
            density: 1.0,
            // It keeps the balance with the field.
            pressure: 0.5 + 0.5 * (1.0 - field * field),
            ..State::default()
        }
    };
    let seed = now.seed;
    // The potential of the two fields, and some waves along the sheet.
    let field = |[x, y, _]: [f64; 3]| {
        let up = (y - 0.5) / SHEET;
        let high = libm::cosh(up);
        let waves: f64 = (1..=12)
            .map(|n| {
                let n = f64::from(n);
                let phase = TAU * noise([n, 0.0, 0.0], seed);
                libm::cos(PI * n * x + phase)
            })
            .sum();
        [
            0.0,
            0.0,
            SHEET * libm::log(high) + 1e-4 * waves / (high * high),
        ]
    };
    let mut settings = Settings::slow(cells, spacing).between([WRAP, [Edge::Wall; 2], WRAP]);
    settings.method = method(now);
    settings.resistance = resistance(now);
    let start = Start::new(&gas).potential(&field);
    Ok(Plasma::new(gpu, settings, &start)?)
}

/// The field that has gone through the sheet: half of all that points up or down in it.
pub fn joined(row: &[State<f32>]) -> f64 {
    let all: f64 = row.iter().map(|gas| libm::fabs(gas.field[1].into())).sum();
    0.5 * all / row.len() as f64 * f64::from(ISLANDS[0])
}

pub fn slip(plasma: &mut Plasma, now: &Choices) {
    plasma.set_resistance(resistance(now));
}

/// A piece of a disk that turns once in 2π, with a weak field through it.
const TURNING: Shear = Shear {
    spin: 1.0,
    shear: 1.5,
};

pub fn shear(gpu: &GpuContext, now: &Choices) -> Result<Plasma> {
    let strong = knob(now, 0);
    let seed = now.seed;
    let gas = |at: [f64; 3]| State {
        density: 1.0,
        pressure: 1.0,
        speed: [
            1e-3 * noise(at, seed),
            0.0,
            1e-3 * noise(at, seed.wrapping_add(1)),
        ],
        ..State::default()
    };
    let mut settings = Settings::slow([now.cells, now.cells, 1], 1.0 / f64::from(now.cells));
    settings.shear = Some(TURNING);
    settings.method = method(now);
    let start = Start::new(&gas).field([0.0, strong, 0.0]);
    Ok(Plasma::new(gpu, settings, &start)?)
}

/// How far the two ends of an arch are from its middle, how deep they are below the ground, and how
/// wide the whirls are that turn them.
const FEET: [f64; 3] = [0.6, 0.5, 0.3];
/// How fast the ground goes there.
const TWIST: f64 = 0.06;
/// Pull of the ground, and the pressure for each density of the gas.
const PULL: f64 = 0.002;
const WARM: f64 = 0.002;

/// The field of an arch above the ground of the Sun, whose ends are turned.
pub fn arch(gpu: &GpuContext, now: &Choices) -> Result<Plasma> {
    let cool = knob(now, 1);
    let (cells, spacing) = cells(now.cells, ARCH);
    let middle = [0, 2].map(|axis| 0.5 * f64::from(cells[axis]) * spacing);
    let [out, deep, wide] = FEET;
    let gas = |[x, y, z]: [f64; 3]| {
        let (x, z) = (x - middle[0], z - middle[1]);
        let density = libm::exp(-y * PULL / WARM);
        // A cloud on the arch.
        let off = [x / 0.35, (y - 0.62) / 0.13, z / 0.13];
        let cloud = libm::exp(-off.iter().map(|part| part * part).sum::<f64>());
        State {
            density: density * (1.0 + (cool - 1.0) * cloud),
            pressure: WARM * density,
            ..State::default()
        }
    };
    // Below the ground there are two ends of a magnet, each with a thin tube that leads away
    // downwards. At the ground above them the field is 1.
    let field = |[x, y, z]: [f64; 3]| {
        let mut sum = [0.0; 3];
        for way in [-1.0, 1.0] {
            let [x, y, z] = [x - middle[0] - way * out, y + deep, z - middle[1]];
            let r = libm::sqrt(x * x + y * y + z * z);
            let part = -way * deep * deep / (r * (r + y)).max(1e-9);
            sum[0] += part * z;
            sum[2] -= part * x;
        }
        sum
    };
    let fall = |[_, y, _]: [f64; 3]| PULL * y;
    let drive = |[x, _, z]: [f64; 3]| {
        let mut sum = [0.0; 3];
        for way in [-1.0, 1.0] {
            let [x, z] = [x - middle[0] - way * out, z - middle[1]];
            let turn = libm::exp(-(x * x + z * z) / (wide * wide)) / wide;
            sum[0] += TWIST * turn * z;
            sum[2] -= TWIST * turn * x;
        }
        sum
    };
    let mut settings =
        Settings::slow(cells, spacing).between([OPEN, [Edge::Rooted, Edge::Open], OPEN]);
    settings.method = method(now);
    settings.least = [1e-3, 1e-7];
    // It hardly gets warmer when it is pressed, as where heat flows quickly along the field.
    settings.heat_ratio = 1.05;
    let start = Start::new(&gas).potential(&field).fall(&fall).drive(&drive);
    Ok(Plasma::new(gpu, settings, &start)?)
}

pub fn drive(plasma: &mut Plasma, now: &Choices) {
    plasma.set_drive(now.knobs[0]);
}

/// Where threads begin: around the two ends of an arch.
pub fn feet(_: &Choices) -> Vec<[f32; 3]> {
    let mut seeds = vec![];
    let middle = [0.5 * ARCH[0], 0.5 * ARCH[2]];
    for way in [-1.0_f32, 1.0] {
        for ring in 1..=4 {
            let radius = 0.07 * ring as f32;
            let count = 4 + 2 * ring;
            for n in 0..count {
                let turn =
                    std::f32::consts::TAU * (n as f32 + 0.5 * (ring % 2) as f32) / count as f32;
                seeds.push([
                    middle[0] + way * FEET[0] as f32 + radius * libm::cosf(turn),
                    0.02,
                    middle[1] + radius * libm::sinf(turn),
                ]);
            }
        }
    }
    seeds
}

/// Threads through a plane across the field of a blast.
pub fn across(_: &Choices) -> Vec<[f32; 3]> {
    let mut seeds = vec![];
    for i in -3..=3 {
        for k in -3..=3 {
            let (i, k) = (i as f32 * 0.09, k as f32 * 0.12);
            // The field points up and to the right.
            seeds.push([0.5 + i, 0.5 - i, 0.5 + k]);
        }
    }
    seeds
}

/// Threads that start in rings around the way of a jet.
pub fn around(_: &Choices) -> Vec<[f32; 3]> {
    let mut seeds = vec![];
    for place in [1.0, 9.0, 17.0] {
        for radius in [0.6_f32, 2.2] {
            for n in 0..10 {
                let turn = std::f32::consts::TAU * n as f32 / 10.0;
                let middle = 0.5 * JET_3D[1];
                seeds.push([
                    place,
                    middle + radius * libm::cosf(turn),
                    middle + radius * libm::sinf(turn),
                ]);
            }
        }
    }
    seeds
}

pub fn no_seeds(_: &Choices) -> Vec<[f32; 3]> {
    vec![]
}

pub fn leave(_: &mut Plasma, _: &Choices) {}

/// Energy that is neither field nor heat.
fn motion(all: &Totals) -> f64 {
    all.energy - all.field - all.heat
}

fn percent(part: f64) -> String {
    format!("{:.1} %", 100.0 * part)
}

/// How the energy is shared, and that nothing gets lost.
pub fn shares(run: &Run, _: &Choices) -> Vec<Fact> {
    let last = run.story.last();
    let mut facts = energies(&last);
    let kept = last.energy / run.story.first.energy;
    facts.push(Fact::known(
        "Energy, by the start",
        format!("{kept:.5}"),
        "1",
    ));
    facts.push(divergence(&last));
    facts
}

fn energies(last: &Totals) -> Vec<Fact> {
    vec![
        Fact::new("Energy of the field", percent(last.field / last.energy)),
        Fact::new("Energy of the motion", percent(motion(last) / last.energy)),
        Fact::new("Heat", percent(last.heat / last.energy)),
    ]
}

fn divergence(last: &Totals) -> Fact {
    Fact::known(
        "Field that begins or ends",
        format!("{}", last.divergence),
        "0",
    )
}

/// Where gas can leave the box.
pub fn open_shares(run: &Run, _: &Choices) -> Vec<Fact> {
    let last = run.story.last();
    let mut facts = energies(&last);
    facts.push(divergence(&last));
    facts
}

/// The energy of the field and of the motion through the time.
pub fn shares_plot(run: &Run, _: &Choices) -> Plots {
    let all = run.story.first.energy;
    let curves = vec![
        Curve {
            name: "field",
            points: run.story.curve(|totals| totals.field / all),
            colour: MEASURED,
        },
        Curve {
            name: "motion",
            points: run.story.curve(|totals| motion(totals) / all),
            colour: KNOWN,
        },
    ];
    vec![("ENERGY BY THE TIME", curves)]
}

/// How long a jet is watched for its speed.
const WHILE: f64 = 8.0;

pub fn jet_facts(run: &Run, now: &Choices) -> Vec<Fact> {
    let long = f64::from(run.settings().cells()[0]);
    let long = long * spacing(run);
    let last = run.story.followed.last().map_or(0.0, |at| at[1]);
    let speed = run.story.slope(WHILE).map(|speed| speed * long);
    let known = head_speed(now, run.settings().heat_ratio);
    vec![
        Fact::new("Length of the jet", format!("{:.1}", last * long)),
        Fact::known(
            "Speed of its head",
            speed.map_or("-".to_owned(), |speed| format!("{speed:.2} c")),
            format!("{known:.2} c"),
        ),
        divergence(&run.story.last()),
    ]
}

fn spacing(run: &Run) -> f64 {
    match run.world() {
        ferron_plasma::World::Flat { spacing, .. } => spacing,
        ferron_plasma::World::Hole(_) => 0.0,
    }
}

pub fn jet_plot(run: &Run, _: &Choices) -> Plots {
    let long = f64::from(run.settings().cells()[0]) * spacing(run);
    let points = run.story.followed.iter();
    let curve = Curve {
        name: "",
        points: points
            .map(|[time, at]| [*time as f32, (at * long) as f32])
            .collect(),
        colour: MEASURED,
    };
    vec![("LENGTH OF THE JET BY THE TIME", vec![curve])]
}

pub fn islands_facts(run: &Run, now: &Choices) -> Vec<Fact> {
    // The field and the density are 1, and so is the speed of Alfvén.
    let long = f64::from(ISLANDS[0]);
    let number = long / resistance(now);
    let sheet = long / libm::sqrt(number) / spacing(run);
    let joined = run.story.followed.last().map_or(0.0, |at| at[1]);
    let rate = run.story.slope(0.5).unwrap_or(0.0);
    let steady = 1.0 / libm::sqrt(number);
    // Islands make it faster, where there are some.
    let known = if number > 1e4 { 0.01 } else { steady };
    vec![
        Fact::new("Lundquist number", format!("{number:.1e}")),
        Fact::new("Cells across a thin sheet", format!("{sheet:.1}")),
        Fact::new("Field that was joined", percent(joined / 0.5)),
        Fact::known(
            "Joined in a unit of time",
            format!("{rate:.4}"),
            format!("{known:.4}"),
        ),
        divergence(&run.story.last()),
    ]
}

pub fn islands_plot(run: &Run, now: &Choices) -> Plots {
    let points = run.story.followed.iter();
    let curve = Curve {
        name: "",
        points: points
            .map(|[time, at]| [*time as f32, *at as f32])
            .collect(),
        colour: MEASURED,
    };
    let mut plots = vec![("FIELD THAT WAS JOINED BY THE TIME", vec![curve])];
    plots.extend(shares_plot(run, now));
    plots
}

/// How much field there is besides that from the start.
fn new_field(run: &Run) -> impl Iterator<Item = [f64; 2]> + Clone {
    let first = run.story.first.field;
    let samples = run.story.samples.iter();
    samples.map(move |(time, totals)| [*time, totals.field - first])
}

pub fn shear_facts(run: &Run, now: &Choices) -> Vec<Fact> {
    let field = knob(now, 0);
    // The fastest of the waves that fit into the box.
    let known = (1..200)
        .map(|n| disk_growth(TURNING.spin, TURNING.shear, field, TAU * f64::from(n)))
        .fold(0.0, f64::max);
    // While it is small, but no longer noise. The energy goes with the square.
    let early = new_field(run).filter(|at| at[1] > 1e-5 && at[1] < 3e-3);
    let logs = early.map(|at| [at[0], 0.5 * libm::log(at[1])]);
    let rate = slope(logs);
    let last = run.story.last();
    vec![
        Fact::new(
            "Circles of the disk",
            format!("{:.2}", run.story.time() / TAU),
        ),
        Fact::known(
            "The field grows by",
            rate.map_or("-".to_owned(), |rate| format!("{rate:.3}")),
            format!("{known:.3}"),
        ),
        Fact::new(
            "Field by that of the start",
            format!("{:.1}", libm::sqrt(last.field / run.story.first.field)),
        ),
        divergence(&last),
    ]
}

pub fn shear_plot(run: &Run, _: &Choices) -> Plots {
    let points = new_field(run).filter(|at| at[1] > 1e-7);
    let points = points.map(|at| [at[0] as f32, libm::log10(at[1]) as f32]);
    let curve = Curve {
        name: "",
        points: points.collect(),
        colour: MEASURED,
    };
    vec![("NEW ENERGY OF THE FIELD, AS A LOGARITHM", vec![curve])]
}

/// How far the ends of the arch have been turned against each other, if nothing slips.
fn turned(now: &Choices, time: f64) -> f64 {
    2.0 * knob(now, 0) * TWIST / FEET[2] * time / TAU
}

pub fn arch_facts(run: &Run, now: &Choices) -> Vec<Fact> {
    let (first, last) = (run.story.first, run.story.last());
    vec![
        Fact::known(
            "Turns of the arch",
            format!("{:.2}", turned(now, run.story.time())),
            "1.75",
        ),
        Fact::new(
            "Energy of the field, by the start",
            format!("{:.3}", last.field / first.field),
        ),
        Fact::new(
            "Energy of the motion, by it",
            format!("{:.4}", motion(&last).max(0.0) / first.field),
        ),
        divergence(&last),
    ]
}
