//! Atoms that give light energy, against the rate equations of a laser and what warm matter does.

use std::f64::consts::TAU;

use ferron_fields::{
    Atoms, D2, D3, Dim, Edge, Map, Maxwell, MaxwellSettings, Rich, Stencil, known,
};
use ferron_gpu::GpuContext;

use crate::common::{close, lavapipe, noise, submit};
use crate::maxwell::{cavity, film, film_formula, plane, run};

const WIDE: Stencil = Stencil::Wide { shortest: 8.0 };

/// A tube of 40 cells whose ends are the same place, with a wave of `long` cells that goes around.
fn ring(gpu: &GpuContext, matter: Rich, long: u32, amplitude: f32) -> Maxwell<D2> {
    let mut settings = MaxwellSettings::<D2>::new(vec![matter.into()], 1.0);
    settings.edges = [[Edge::Wrap; 2]; 2];
    settings.stencil = WIDE;
    settings.time_step = 0.7 * settings.longest_time_step(1.0);
    let map = Map::<D2>::new([2 * long, 4], 1.0);
    let wave = [TAU / f64::from(long), 0.0, 0.0];
    let index = settings.matter[0].permittivity(0.0)[0].sqrt();
    let (mut start, _) = plane(&settings, &map, wave, index, [0.0, 0.0, 1.0], |_| 1.0);
    start.iter_mut().for_each(|value| *value *= amplitude);
    let maxwell = Maxwell::new(gpu, settings, map).expect("valid settings");
    submit(gpu, |encoder| {
        maxwell
            .encode_values(gpu, encoder, &start)
            .expect("the size is right");
    });
    maxwell
}

fn atoms() -> Atoms {
    Atoms {
        frequency: 0.05,
        width: 0.12,
        strength: 0.1,
        energy: 1.0,
        density: f32::INFINITY,
        pump: 0.0,
        stays: [10.0, 1500.0, 10.0],
        two: false,
        seed: 1,
    }
}

/// Light and atoms in a ring over time, and what the rate equations say.
#[test]
fn a_laser_does_what_the_rate_equations_say() {
    let gpu = lavapipe();
    let loss = 0.005_f32;
    let mut laser = known::Laser {
        gain: known::gain(&atoms(), 1.0),
        loss: f64::from(loss),
        width: f64::from(atoms().width),
        pump: 0.0,
        stays: atoms().stays.map(f64::from),
    };
    let weakest = laser.threshold();
    println!(
        "threshold: a pump of {weakest:.3e}, {:.4} ahead",
        laser.balance()
    );
    let mut slopes = vec![];
    for times in [0.8, 3.0, 4.5] {
        laser.pump = times * weakest;
        let matter = Rich {
            conductivity: loss,
            atoms: Some(Atoms {
                pump: laser.pump as f32,
                ..atoms()
            }),
            ..Rich::glass(1.0)
        };
        let mut maxwell = ring(&gpu, matter, 20, 3e-3);
        let volume = 160.0;
        let step = f64::from(maxwell.settings().time_step);
        // It starts with more atoms ahead than it needs.
        let levels = [0.0, 1.2 * laser.balance(), 0.0];
        submit(&gpu, |encoder| {
            maxwell.encode_levels(&gpu, encoder, levels.map(|x| x as f32));
        });
        // The atoms have to find the beat of the light first.
        run(&gpu, &mut maxwell, 200);
        let mut now = known::Lasing {
            light: maxwell.energy(&gpu).expect("read")[0] / volume,
            levels: maxwell.levels(&gpu).expect("read").map(|x| x / volume),
        };
        let mut worst: f64 = 0.0;
        let mut series: Vec<[f64; 2]> = vec![];
        for _ in 0..240 {
            run(&gpu, &mut maxwell, 100);
            (0..20).for_each(|_| now = laser.after(now, 5.0 * step));
            let light = maxwell.energy(&gpu).expect("read")[0] / volume;
            series.push([light, now.light]);
            worst = worst.max((light - now.light).abs());
        }
        let top = |i: usize| series.iter().map(|x| x[i]).fold(0.0, f64::max);
        // When the light goes up through its last strength, and then when it is highest.
        let last = laser.steady().light;
        let peaks = |i: usize| -> Vec<f64> {
            (1..series.len() - 1)
                .filter(|&k| {
                    let [a, b, c] = [k - 1, k, k + 1].map(|k| series[k][i]);
                    a < b && b >= c && b > 1.01 * last
                })
                .map(|k| (k as f64 + 1.0) * 100.0 * step)
                .collect()
        };
        println!(
            "{times} times the threshold: off by {:.2}% of the highest, {:.4e}",
            100.0 * worst / top(1).max(1e-9),
            top(1)
        );
        let levels = maxwell.levels(&gpu).expect("read").map(|x| x / volume);
        for (got, expected) in levels.iter().zip(now.levels) {
            assert!((got - expected).abs() < 1e-3, "{got} {expected}");
        }
        let end = series.last().expect("some")[0];
        if times < 1.0 {
            assert!(end < 0.02 * series[0][0], "{end}");
            continue;
        }
        let [got, expected] = [0, 1].map(peaks);
        println!("  spikes at {got:.0?}, {expected:.0?} expected");
        assert!(worst < 0.06 * top(1), "{worst}");
        close("  strength of the first", top(0), top(1), 0.06);
        close("  steady light", end, last, 0.02);
        if got.len() > 2 {
            let [spikes, _] = laser.spikes();
            let apart = (got[2] - got[1], expected[2] - expected[1]);
            println!(
                "  short formula for the time between spikes: {:.0}",
                1.0 / spikes
            );
            close("  time between spikes", apart.0, apart.1, 0.05);
        }
        slopes.push([laser.pump, end]);
    }
    // Above the threshold, the light grows evenly with the pump, but for the atoms that are missing in
    // level 0.
    let [one, two] = [slopes[0], slopes[1]];
    let slope = (two[1] - one[1]) / (two[0] - one[0]);
    let zero = one[0] - one[1] / slope;
    close("threshold from the light", zero, weakest, 0.05);
}

/// Atoms with two levels take weak light, and let strong light pass because half of them can't take any
/// more.
#[test]
fn strong_light_opens_its_way() {
    let gpu = lavapipe();
    let atoms = Atoms {
        two: true,
        strength: 0.004,
        stays: [1.0, 200.0, 1.0],
        ..atoms()
    };
    let gain = known::gain(&atoms, 1.0);
    let width = f64::from(atoms.width);
    let volume = 160.0;
    for amplitude in [0.02, 1.0, 2.5] {
        let matter = Rich {
            atoms: Some(atoms),
            ..Rich::glass(1.0)
        };
        let mut maxwell = ring(&gpu, matter, 20, amplitude);
        let step = f64::from(maxwell.settings().time_step);
        // The atoms have to find the beat of the light first.
        run(&gpu, &mut maxwell, 100);
        let first = maxwell.energy(&gpu).expect("read")[0] / volume;
        let mut light = first;
        let mut lifted = maxwell.levels(&gpu).expect("read")[1] / volume;
        let mut worst: f64 = 0.0;
        for _ in 0..30 {
            run(&gpu, &mut maxwell, 20);
            // How light and atoms change, in small steps with a look ahead.
            let slope = |light: f64, lifted: f64| {
                let grows = gain * (2.0 * lifted - 1.0);
                let changes = grows / (1.0 + grows / width) * light;
                [changes, -changes - lifted / f64::from(atoms.stays[1])]
            };
            for _ in 0..20 {
                let [a, b] = slope(light, lifted);
                let [c, d] = slope(light + 0.5 * step * a, lifted + 0.5 * step * b);
                light += step * c;
                lifted += step * d;
            }
            let got = maxwell.energy(&gpu).expect("read")[0] / volume;
            worst = worst.max((got - light).abs() / first);
        }
        let left = light / first;
        println!("amplitude {amplitude}: {left:.4} is left, off by at most {worst:.4}");
        assert!(worst < 0.02, "{worst}");
        // Weak light finds all atoms in level 1.
        if amplitude < 0.1 {
            let weak = -gain / (1.0 - gain / width);
            let expected = libm::exp(weak * 600.0 * step);
            close("  weak light", left, expected, 0.02);
        }
    }
}

/// Atoms whose levels never change.
fn frozen(atoms: Atoms) -> Atoms {
    Atoms {
        energy: 1e20,
        stays: [f32::INFINITY; 3],
        ..atoms
    }
}

#[test]
fn weak_light_gains_what_the_formula_says() {
    let long = 40.0;
    for (name, tuned, levels) in [
        ("atoms at rest in level 0", 1.0, [0.0; 3]),
        ("more in level 1", 1.0, [0.8, 0.1, 0.0]),
        ("more in level 2", 1.0, [0.0, 0.8, 0.1]),
        ("more in level 2, off the line", 0.85, [0.1, 0.8, 0.0]),
    ] {
        let atoms = frozen(Atoms {
            frequency: (tuned / long) as f32,
            width: 0.04,
            strength: 0.2,
            ..atoms()
        });
        let matter = Rich {
            atoms: Some(atoms),
            ..Rich::glass(1.4)
        };
        let thick = 25.0;
        let got = film(matter.into(), levels, thick, long as f32);
        let ahead = f64::from(levels[1] - levels[0]);
        let [real, imaginary] = known::atoms_permittivity(&atoms, ahead, 1.0 / long);
        let whole = [f64::from(1.4_f32 * 1.4) + real, imaginary];
        let expected = film_formula(whole, f64::from(thick), long);
        println!(
            "{name}: {:.4} comes back, {:.4}; {:.4} goes through, {:.4}",
            got[0], expected[0], got[1], expected[1]
        );
        for (got, expected) in got.iter().zip(expected) {
            assert!(
                (got - expected).abs() < 0.02 * expected.max(1.0),
                "{got} {expected}"
            );
        }
        assert!(levels[1] < 0.5 || got[1] > 1.2);
    }
}

/// How much light there is in a closed box of warm atoms, by what there should be. All ways to swing
/// have the same energy in the end, and photons there are `two / (one - two)` for each of them.
fn glow<D: Dim>(size: D::PerAxis<u32>, seed: u32) -> (f64, f64) {
    let gpu = lavapipe();
    let photon = 0.02;
    let [one, two] = [0.7, 0.3];
    let atoms = frozen(Atoms {
        frequency: 0.1,
        width: 1.0,
        strength: 1.0,
        density: 1e20 / photon as f32,
        seed,
        ..atoms()
    });
    let matter = Rich {
        atoms: Some(atoms),
        ..Rich::glass(1.0)
    };
    let mut settings = cavity::<D>(vec![matter.into()], Stencil::Simple, 0.3);
    settings.time_step = 0.3;
    let map = Map::<D>::new(size, 1.0);
    let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
    submit(&gpu, |encoder| {
        maxwell.encode_levels(&gpu, encoder, [one as f32, two as f32, 0.0]);
    });
    run(&gpu, &mut maxwell, 1000);
    let mut sum = 0.0;
    let samples = 250;
    for _ in 0..samples {
        run(&gpu, &mut maxwell, 40);
        sum += maxwell.energy(&gpu).expect("read")[0];
    }
    // The edges that aren't on a wall, and the corners between them.
    let inside: Vec<f64> = (0..D::AXES)
        .map(|axis| f64::from(size[axis]) - 1.0)
        .collect();
    let corners: f64 = inside.iter().product();
    let ways = if D::AXES == 2 {
        corners
    } else {
        // As many fields as there are corners have no curl. They are between the atoms alone, which
        // hold most of their energy.
        let edges = inside.iter().map(|n| corners / n * (n + 1.0)).sum::<f64>();
        let bound = (one - two) * f64::from(atoms.strength);
        edges - corners + 0.5 * corners * bound / (bound + 1.0)
    };
    let each = photon * two / (one - two);
    (sum / f64::from(samples), ways * each)
}

#[test]
fn warm_atoms_glow_as_planck_said() {
    let (got, expected) = glow::<D2>([14, 12], 1);
    close("light in a flat box", got, expected, 0.03);
    // It is random, but always the same with the same seed.
    assert!(got == glow::<D2>([14, 12], 1).0 && got != glow::<D2>([14, 12], 2).0);
}

#[test]
fn warm_atoms_glow_in_3d_too() {
    let (got, expected) = glow::<D3>([7, 6, 5], 1);
    close("light in a box", got, expected, 0.03);
}

#[test]
fn atoms_and_light_keep_their_energy() {
    let gpu = lavapipe();
    let atoms = Atoms {
        stays: [f32::INFINITY; 3],
        strength: 0.5,
        energy: 0.7,
        ..atoms()
    };
    let matter = Rich {
        atoms: Some(atoms),
        ..Rich::glass(1.3)
    };
    let settings = cavity::<D3>(vec![matter.into()], WIDE, 0.9);
    let map = Map::<D3>::new([16, 15, 14], 1.0);
    let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
    submit(&gpu, |encoder| {
        let start = noise(5, 16 * 15 * 14 * 6);
        maxwell
            .encode_values(&gpu, encoder, &start)
            .expect("the size is right");
        maxwell.encode_levels(&gpu, encoder, [0.1, 0.5, 0.0]);
    });
    run(&gpu, &mut maxwell, 1);
    let all = |maxwell: &Maxwell<D3>| {
        let light = maxwell.energy(&gpu).expect("read")[0];
        let levels = maxwell.levels(&gpu).expect("read");
        [light, f64::from(atoms.energy) * levels[1]]
    };
    let before = all(&maxwell);
    for _ in 0..4 {
        run(&gpu, &mut maxwell, 300);
        let now = all(&maxwell);
        let off = (now[0] + now[1]) / (before[0] + before[1]) - 1.0;
        println!("light {:.1}, atoms {:.1}: off by {off:.1e}", now[0], now[1]);
        assert!(off.abs() < 1e-5, "{off:e}");
    }
    let given = before[1] - all(&maxwell)[1];
    assert!(given.abs() > 0.02 * before[0], "{given}");
}
