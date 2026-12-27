//! Gas around a black hole: how each scene begins, and what is measured in it.

use std::f64::consts::PI;

use anyhow::Result;
use ferron_blackhole::kerr::r_isco;
use ferron_blackhole::sources::SGR_A;
use ferron_gpu::GpuContext;
use ferron_plasma::known::{Loops, Spread, Torus, noise};
use ferron_plasma::{Edge, Hole, Plasma, Settings, Start, State};

use super::run::{Run, method};
use super::story::{Curve, Plots};
use super::{Choices, Fact, KNOWN, MEASURED};

/// How long what falls in is averaged, in units of the mass.
const WHILE: f64 = 100.0;

/// The ring that many programs were compared with (Porth et al. 2019), or one further out with so
/// much field that the hole can't take all of it (Tchekhovskoy et al. 2011).
fn ring(gpu: &GpuContext, now: &Choices, deep: bool, strong: bool) -> Result<Plasma> {
    let [spin, field] = [0, 1].map(|index| f64::from(now.knobs[index]));
    let n = now.cells;
    // Cells around the axis are joined next to it, eight at the most.
    let around = if deep { (n / 12).max(1) * 8 } else { 1 };
    let cells = [n, if deep { 2 * n / 3 } else { 3 * n / 4 }, around];
    let (ring, spread, outer) = if strong {
        let ring = Torus {
            spin,
            inner: 20.0,
            densest: 41.0,
            heat_ratio: 13.0 / 9.0,
        };
        (ring, Spread::Strong, 300.0)
    } else {
        let ring = Torus {
            spin,
            ..Torus::COMPARED
        };
        (ring, Spread::Weak, 50.0)
    };
    let mut settings = Settings::hole(Hole {
        cells,
        spin,
        inner: 0.89 * (1.0 + libm::sqrt(1.0 - spin * spin)),
        outer,
        squeeze: 0.3,
        beyond: Edge::Open,
    });
    settings.heat_ratio = ring.heat_ratio;
    settings.method = method(now);
    let loops = Loops::new(ring, spread, 100.0 / (field * field));
    let seed = now.seed;
    let gas = |at: [f64; 3]| {
        let mut gas: State = ring.at(at[0], at[1]).unwrap_or_default();
        gas.pressure *= 1.0 + 0.04 * noise(at, seed);
        gas
    };
    let field = |at: [f64; 3]| loops.at(at);
    let start = Start::new(&gas).potential(&field);
    Ok(Plasma::new(gpu, settings, &start)?)
}

pub fn ring_flat(gpu: &GpuContext, now: &Choices) -> Result<Plasma> {
    ring(gpu, now, false, false)
}

pub fn ring_deep(gpu: &GpuContext, now: &Choices) -> Result<Plasma> {
    ring(gpu, now, true, false)
}

pub fn strong_flat(gpu: &GpuContext, now: &Choices) -> Result<Plasma> {
    ring(gpu, now, false, true)
}

pub fn strong_deep(gpu: &GpuContext, now: &Choices) -> Result<Plasma> {
    ring(gpu, now, true, true)
}

/// A field that points away from the hole on all sides, and hardly any gas.
pub fn spokes(gpu: &GpuContext, now: &Choices) -> Result<Plasma> {
    let spin = f64::from(now.knobs[0]);
    let mut settings = Settings::hole(Hole {
        cells: [now.cells, 3 * now.cells / 4, 1],
        spin,
        inner: 0.89 * (1.0 + libm::sqrt(1.0 - spin * spin)),
        outer: 100.0,
        squeeze: 0.0,
        beyond: Edge::Open,
    });
    settings.least = [1e-5, 1e-7];
    settings.magnetic = 1000.0;
    settings.method = method(now);
    let gas = |_: [f64; 3]| State::default();
    let away = |[_, theta, _]: [f64; 3]| [0.0, 0.0, -libm::cos(theta)];
    let start = Start::new(&gas).potential(&away);
    Ok(Plasma::new(gpu, settings, &start)?)
}

/// Threads that start above the horizon and in the ring.
pub fn threads(now: &Choices) -> Vec<[f32; 3]> {
    let spin = now.knobs[0];
    let near = 1.25 * (1.0 + libm::sqrtf(1.0 - spin * spin));
    let mut seeds = vec![];
    let tau = std::f32::consts::TAU;
    for up in [-1.0, 1.0] {
        for (lean, count) in [(0.25_f32, 6), (0.7, 10)] {
            for n in 0..count {
                let turn = tau * n as f32 / count as f32;
                let flat = near * libm::sinf(lean);
                seeds.push([
                    flat * libm::cosf(turn),
                    up * near * libm::cosf(lean),
                    flat * libm::sinf(turn),
                ]);
            }
        }
    }
    for radius in [5.0, 9.0, 14.0] {
        for n in 0..8 {
            let turn = tau * (n as f32 + 0.1 * radius) / 8.0;
            seeds.push([radius * libm::cosf(turn), 0.5, radius * libm::sinf(turn)]);
        }
    }
    seeds
}

pub fn no_threads(_: &Choices) -> Vec<[f32; 3]> {
    vec![]
}

/// Angular momentum and energy that a thin disk brings into the hole for each mass: those at the
/// innermost circle that is stable (Novikov and Thorne 1973).
fn thin_disk(spin: f64) -> [f64; 2] {
    let r = r_isco(spin);
    let root = libm::sqrt(r);
    let below = libm::sqrt(1.0 - 3.0 / r + 2.0 * spin / (r * root));
    [
        root * (1.0 - 2.0 * spin / (r * root) + spin * spin / (r * r)) / below,
        (1.0 - 2.0 / r + spin / (r * root)) / below,
    ]
}

fn spin(run: &Run) -> f64 {
    run.hole().map_or(0.0, |hole| hole.spin)
}

/// What the field takes out of a hole that turns, for each unit of time: `Φ² Ω² / 6π` (Blandford
/// and Znajek 1977), with the correction for fast ones by Tchekhovskoy et al. (2010).
fn power(run: &Run, field: f64) -> f64 {
    let turn = run
        .hole()
        .map_or(0.0, |hole| hole.spin / (2.0 * hole.horizon()));
    let square = turn * turn;
    let more = 1.0 + 1.38 * square - 9.2 * square * square;
    field * field * square / (6.0 * PI) * more
}

fn orbits(run: &Run, radius: f64) -> Fact {
    let circle = 2.0 * PI * (radius * libm::sqrt(radius) + spin(run));
    let circles = run.story.time() / circle;
    Fact::new("Circles of the ring", format!("{circles:.2}"))
}

pub fn ring_facts(run: &Run, _: &Choices) -> Vec<Fact> {
    let mut facts = vec![orbits(run, Torus::COMPARED.densest)];
    facts.extend(falling(run));
    facts
}

fn falling(run: &Run) -> Vec<Fact> {
    let Some(fall) = run.story.fall(WHILE).filter(|fall| fall.mass > 1e-3) else {
        return vec![Fact::new("Falls in, by the time", "nothing yet")];
    };
    let [turn, energy] = thin_disk(spin(run));
    vec![
        Fact::new("Falls in, by the time", format!("{:.3}", fall.mass)),
        Fact::known(
            "Spin that it brings",
            format!("{:.2}", fall.momentum / fall.mass),
            format!("{turn:.2}"),
        ),
        Fact::known(
            "Energy that gets away",
            format!("{:.1} %", 100.0 * fall.efficiency()),
            format!("{:.1} %", 100.0 * (1.0 - energy)),
        ),
        Fact::new("Field on the hole", format!("{:.2}", fall.magnetism())),
    ]
}

pub fn strong_facts(run: &Run, _: &Choices) -> Vec<Fact> {
    let mut facts = vec![orbits(run, 41.0)];
    let Some(fall) = run.story.fall(WHILE).filter(|fall| fall.mass > 1e-3) else {
        facts.push(Fact::new("Falls in, by the time", "nothing yet"));
        return facts;
    };
    facts.extend([
        Fact::new("Falls in, by the time", format!("{:.3}", fall.mass)),
        Fact::known(
            "Field on the hole",
            format!("{:.1}", fall.magnetism()),
            "15",
        ),
        Fact::known(
            "Energy out, by the mass in",
            format!("{:.0} %", 100.0 * fall.efficiency()),
            format!("{:.0} %", 100.0 * power(run, fall.field) / fall.mass),
        ),
    ]);
    facts
}

pub fn spokes_facts(run: &Run, _: &Choices) -> Vec<Fact> {
    let Some(hole) = run.hole() else {
        return vec![];
    };
    let mut facts = vec![Fact::new(
        "The hole turns by",
        format!("{:.3}", hole.spin / (2.0 * hole.horizon())),
    )];
    if let Some(fall) = run.story.fall(20.0) {
        facts.push(Fact::known(
            "Power from its spin",
            format!("{:.4}", -fall.energy),
            format!("{:.4}", power(run, fall.field)),
        ));
    }
    facts
}

pub fn falls_plot(run: &Run, _: &Choices) -> Plots {
    let story = &run.story;
    let curve = |points, colour| {
        vec![Curve {
            name: "",
            points,
            colour,
        }]
    };
    vec![
        (
            "WHAT FALLS IN BY THE TIME",
            curve(story.fallen(|fall| fall.mass), MEASURED),
        ),
        (
            "FIELD ON THE HOLE",
            curve(story.fallen(|fall| fall.field), KNOWN),
        ),
    ]
}

pub fn power_plot(run: &Run, _: &Choices) -> Plots {
    let curves = vec![
        Curve {
            name: "measured",
            points: run.story.fallen(|fall| -fall.energy),
            colour: MEASURED,
        },
        Curve {
            name: "formula",
            points: run.story.fallen(|fall| power(run, fall.field)),
            colour: KNOWN,
        },
    ];
    vec![("POWER FROM THE SPIN BY THE TIME", curves)]
}

pub fn telescope_facts(run: &Run, _: &Choices) -> Vec<Fact> {
    let hours = run.story.time() * SGR_A.second() / 3600.0;
    let mut facts = vec![Fact::new("At Sgr A* that is", format!("{hours:.1} h"))];
    if let Some(seen) = run.telescope.as_ref().and_then(|telescope| telescope.seen) {
        let measured = &SGR_A.measured;
        let [low, high] = measured.ring;
        let average = measured.average.unwrap_or_default();
        facts.extend([
            Fact::known(
                "Light",
                format!("{:.2} Jy", seen.light),
                format!("{:.1} Jy", measured.light),
            ),
            Fact::known(
                "Ring",
                format!("{:.0} µas", seen.ring),
                format!("{low:.0}-{high:.0} µas"),
            ),
            Fact::known(
                "Polarised",
                format!("{:.0} %", 100.0 * seen.summary.average),
                format!("{:.0}-{:.0} %", average[0], average[1]),
            ),
        ]);
    }
    if let Some(fall) = run.story.fall(WHILE) {
        facts.push(Fact::new(
            "Falls in, by the time",
            format!("{:.3}", fall.mass),
        ));
    }
    facts
}

pub fn light_plot(run: &Run, now: &Choices) -> Plots {
    let light = run.telescope.as_ref().map(|telescope| &telescope.light);
    let points = light.into_iter().flatten();
    let curve = Curve {
        name: "",
        points: points
            .map(|[time, light]| [*time as f32, *light as f32])
            .collect(),
        colour: KNOWN,
    };
    let mut plots = vec![("LIGHT IN JY BY THE TIME", vec![curve])];
    plots.extend(falls_plot(run, now).into_iter().take(1));
    plots
}
