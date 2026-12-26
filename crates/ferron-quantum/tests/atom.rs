//! An atom with light: everything against a formula, or one way to work it out against the other.

use std::f64::consts::PI;

use ferron_core::Rng;
use ferron_quantum::{AtomSettings, Complex, Delays, LightState, Mixture, Run, known};

const LOW: [Complex; 2] = [Complex::ONE, Complex::ZERO];
const EXCITED: [Complex; 2] = [Complex::ZERO, Complex::ONE];

/// The atom swings, the swings die out, and long after that they come back.
#[test]
fn swings_collapse_and_come_back() {
    let photons = 16.0;
    let light = LightState::Laser(Complex::turned(4.0, 0.3));
    for detuning in [0.0, 1.5] {
        let mut settings = AtomSettings::new(64, 1.0, 0.05);
        settings.detuning = detuning;
        let mut mixture = Mixture::new(settings, light, EXCITED).expect("it makes sense");
        let chances = mixture.light().chances();
        let mut worst: f64 = 0.0;
        for step in 1..=560 {
            mixture.advance(1);
            let time = f64::from(step) * 0.05;
            let expected = known::still_excited_in(&chances, 1.0, detuning, time);
            worst = worst.max((mixture.facts().excited - expected).abs());
        }
        let total = mixture.facts().total;
        println!(
            "detuning {detuning}: off by {worst:.1e} at most, chances sum up to 1 - {:.1e}",
            1.0 - total
        );
        // The chance that there was no room for is missing from the start.
        assert!(worst < 1e-12 && (total - 1.0).abs() < 1e-12);
    }

    // How far the atom swings around the middle.
    let chances = ferron_quantum::Light::new(64, light).chances();
    let swing = |time: f64| {
        let parts = chances.iter().enumerate();
        let sum: Complex = parts
            .map(|(n, chance)| Complex::turned(*chance, 2.0 * libm::sqrt(n as f64 + 1.0) * time))
            .sum();
        sum.size()
    };
    let [collapse, revival] = known::collapse_and_revival(photons, 1.0);
    let quiet = swing(0.3 * revival);
    let found = (0..200)
        .map(|i| revival * (0.7 + 0.003 * f64::from(i)))
        .max_by(|a, b| swing(*a).total_cmp(&swing(*b)))
        .expect("there are some");
    println!(
        "swings of {:.3} at the time {collapse:.2} of collapse, by formula {:.3}; {quiet:.1e} in \
         between; {:.3} at {found:.2}, by formula {revival:.2}",
        swing(collapse),
        libm::exp(-1.0),
        swing(found)
    );
    assert!((swing(collapse) - libm::exp(-1.0)).abs() < 0.02 && quiet < 1e-5);
    assert!((found / revival - 1.0).abs() < 0.01 && swing(found) > 0.4);
}

/// Halfway to the revival the atom has nothing to do with the light any more, and has the same state
/// whatever it was before. The light is in two states at once (Gea-Banacloche, 1990).
#[test]
fn halfway_the_light_is_a_cat() {
    let light = LightState::Laser(Complex::new(6.0, 0.0));
    let settings = AtomSettings::new(90, 1.0, 0.05);
    let [_, revival] = known::collapse_and_revival(36.0, 1.0);
    let mut arrows = vec![];
    for atom in [LOW, EXCITED] {
        let mut mixture = Mixture::new(settings, light, atom).expect("it makes sense");
        // Once the swings are over, both parts of the light belong to two states of the atom that
        // come closer to each other.
        let length = |mixture: &Mixture| {
            let square = mixture.facts().arrow.iter().map(|a| a * a).sum();
            libm::sqrt(square)
        };
        for part in [0.1, 0.25] {
            let steps = (part * revival / 0.05) as u64 - mixture.steps();
            mixture.advance(steps as usize);
            let expected = libm::sin(PI * part);
            let found = length(&mixture);
            println!("at {part} the arrow is {found:.3} long, by formula {expected:.3}");
            assert!((found - expected).abs() < 0.02);
        }
        let steps = (0.5 * revival / 0.05) as u64 - mixture.steps();
        mixture.advance(steps as usize);
        let facts = mixture.facts();
        let length = length(&mixture);
        let picture = mixture.light().wigner(128);
        println!(
            "halfway it is {length:.3} long, and {:.3} of the picture is negative",
            picture.negative()
        );
        assert!(length > 0.95 && picture.negative() > 0.2);
        arrows.push(facts.arrow);
    }
    let same: f64 = arrows[0].iter().zip(arrows[1]).map(|(a, b)| a * b).sum();
    println!("both arrows: {arrows:?}");
    assert!(same > 0.9);
}

/// One excitation with loss on both sides has a formula: two amplitudes that fade.
#[test]
fn one_excitation_fades_as_it_should() {
    let [coupling, leak, decay] = [1.0, 0.4, 0.1];
    let mut errors = vec![];
    for steps in [25, 50, 100] {
        let mut settings = AtomSettings::new(3, coupling, 5.0 / f64::from(steps));
        settings.leak = leak;
        settings.decay = decay;
        let mut mixture =
            Mixture::new(settings, LightState::Number(0), EXCITED).expect("it makes sense");
        let mut worst: f64 = 0.0;
        for step in 1..=steps {
            mixture.advance(1);
            let time = f64::from(step) * settings.time_step;
            let off = 0.25 * (leak - decay);
            let turn = libm::sqrt(coupling * coupling - off * off);
            let (sin, cos) = libm::sincos(turn * time);
            let fade = libm::exp(-0.25 * (leak + decay) * time);
            let atom = fade * (cos + off / turn * sin);
            let light = fade * coupling / turn * sin;
            let facts = mixture.facts();
            worst = worst.max((facts.excited - atom * atom).abs());
            worst = worst.max((facts.photons - light * light).abs());
            assert!((facts.total - 1.0).abs() < 1e-13);
        }
        errors.push(worst);
    }
    let orders = [errors[0] / errors[1], errors[1] / errors[2]].map(libm::log2);
    println!("off by {errors:.7?}, order {orders:.2?}");
    assert!(errors[2] < 1e-4 && orders.iter().all(|order| (order - 2.0).abs() < 0.05));
}

/// Light in a warm world gets as warm, whatever it was before, and its mean number of photons goes
/// there with the rate of the leak.
#[test]
fn light_gets_as_warm_as_the_world() {
    let mut settings = AtomSettings::new(60, 0.0, 0.1);
    settings.leak = 0.5;
    settings.heat = 1.5;
    let mut mixture = Mixture::new(settings, LightState::Number(6), LOW).expect("it makes sense");
    for _ in 0..20 {
        mixture.advance(4);
        let time = mixture.steps() as f64 * 0.1;
        let expected = 1.5 + 4.5 * libm::exp(-0.5 * time);
        assert!((mixture.facts().photons - expected).abs() < 1e-5);
    }
    mixture.advance(600);
    let light = mixture.light();
    let ratio = 1.5 / 2.5;
    let chances = light.chances();
    let expected = |n: usize| 0.4 * libm::pow(ratio, n as f64);
    let worst = (0..40).map(|n| (chances[n] - expected(n)).abs());
    let worst = worst.fold(0.0, f64::max);
    println!("off by {worst:.1e} from heat, pairs {:.6}", light.pairs());
    assert!(worst < 1e-9 && (light.pairs() - 2.0).abs() < 1e-5);
    // And a cold atom in warm light gets warm too.
    settings.coupling = 0.3;
    mixture.set(settings).expect("it makes sense");
    mixture.advance(2000);
    let excited = mixture.facts().excited;
    println!("excited {excited:.6}, by formula {:.6}", 1.5 / 4.0);
    assert!((excited - 1.5 / 4.0).abs() < 1e-5);
}

/// A laser through the mirror makes the light of a laser.
#[test]
fn a_laser_fills_the_mirrors() {
    let mut settings = AtomSettings::new(40, 0.0, 0.05);
    settings.leak = 0.5;
    settings.feed = Complex::new(0.3, 0.4);
    let mut mixture = Mixture::new(settings, LightState::Number(0), LOW).expect("it makes sense");
    mixture.advance(1200);
    let facts = mixture.facts();
    let light = mixture.light();
    let expected = settings.feed * (2.0 / settings.leak);
    println!(
        "{:?} instead of {expected:?}, pairs {:.9}, purity {:.9}",
        facts.amplitude,
        light.pairs(),
        light.purity()
    );
    assert!((facts.amplitude - expected).size() < 2e-4);
    assert!((light.pairs() - 1.0).abs() < 1e-9 && (light.purity() - 1.0).abs() < 1e-9);
    // A flash of the opposite light makes it dark.
    mixture.push(-facts.amplitude);
    assert!(mixture.facts().photons < 1e-9);
}

/// The mean of many runs is the mixture, for any step, because both make the same steps.
#[test]
fn the_mean_of_runs_is_the_mixture() {
    let mut settings = AtomSettings::new(24, 1.0, 0.1);
    settings.detuning = 0.5;
    settings.leak = 0.15;
    settings.decay = 0.2;
    settings.heat = 0.4;
    settings.drive = 0.6;
    settings.feed = Complex::new(0.1, -0.05);
    let light = LightState::Heat(1.0);
    let mut mixture = Mixture::new(settings, light, EXCITED).expect("it makes sense");
    let mut rng = Rng::new(4, 0);
    let count = 4000;
    let mut runs: Vec<Run> = (0..count)
        .map(|_| Run::new(settings, light, EXCITED, &mut rng).expect("it makes sense"))
        .collect();
    let mut gone = 0;
    for _ in 0..4 {
        for _ in 0..15 {
            mixture.advance(1);
            for run in &mut runs {
                gone += run.advance(&mut rng).mirror;
            }
        }
        let expected = mixture.facts();
        let mean = |of: &dyn Fn(&Run) -> f64| {
            let values: Vec<f64> = runs.iter().map(of).collect();
            let mean = values.iter().sum::<f64>() / f64::from(count);
            let square = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>();
            (mean, libm::sqrt(square) / f64::from(count))
        };
        for (name, (mean, error), expected) in [
            (
                "excited",
                mean(&|run| run.facts().excited),
                expected.excited,
            ),
            (
                "photons",
                mean(&|run| run.facts().photons),
                expected.photons,
            ),
            (
                "sideways",
                mean(&|run| run.facts().arrow[0]),
                expected.arrow[0],
            ),
            (
                "amplitude",
                mean(&|run| run.facts().amplitude.im),
                expected.amplitude.im,
            ),
        ] {
            println!("{name}: {mean:.4} ± {error:.4}, the mixture has {expected:.4}");
            assert!((mean - expected).abs() < 4.0 * error);
        }
    }
    assert!(gone > 0);
}

/// An atom in a laser can't send out two photons at once: it has to be excited again first (Kimble,
/// Dagenais and Mandel, 1977).
#[test]
fn photons_of_one_atom_keep_their_distance() {
    for (drive, detuning) in [(3.0, 0.0), (0.2, 0.0), (1.0, 1.0)] {
        let mut settings = AtomSettings::new(1, 0.0, 0.02);
        settings.drive = drive;
        settings.detuning = detuning;
        settings.decay = 1.0;
        let mut mixture =
            Mixture::new(settings, LightState::Number(0), LOW).expect("it makes sense");
        // After a photon, the atom is down. So how often another one follows is how much it is
        // excited by then.
        let mostly = known::mostly_excited(drive, 1.0, detuning);
        let mut worst: f64 = 0.0;
        for step in 1..=1000 {
            mixture.advance(1);
            let time = f64::from(step) * 0.02;
            if detuning == 0.0 {
                let expected = known::after_a_photon(drive, 1.0, time);
                worst = worst.max((mixture.facts().excited / mostly - expected).abs());
            }
        }
        let excited = mixture.facts().excited;
        println!("drive {drive}: off by {worst:.1e}, excited {excited:.6} and {mostly:.6}");
        assert!(worst < 1e-3 && (excited - mostly).abs() < 1e-4);
    }

    // Now count the clicks of a single run, behind a mirror that lets half of the light through.
    let mut settings = AtomSettings::new(1, 0.0, 0.02);
    settings.drive = 3.0;
    settings.decay = 1.0;
    let mut rng = Rng::new(5, 0);
    let mut run = Run::new(settings, LightState::Number(0), LOW, &mut rng).expect("it is fine");
    // Time is counted in steps here.
    let mut delays = Delays::new(40, 10.0);
    let steps = 6_000_000;
    for step in 0..steps {
        if run.advance(&mut rng).side {
            delays.click(f64::from(step), rng.below(2) as usize);
        }
    }
    delays.until(f64::from(steps));
    let [a, b] = delays.clicks();
    let rate = (a + b) as f64 / (f64::from(steps) * 0.02);
    let expected = known::mostly_excited(3.0, 1.0, 0.0);
    println!("{a} and {b} clicks, {rate:.5} in a unit of time, by formula {expected:.5}");
    assert!((rate / expected - 1.0).abs() < 0.01);
    let mut sum = 0.0;
    for [time, value, error] in delays.values() {
        let mean = (0..10).map(|i| {
            let time = time - 5.0 + f64::from(i);
            known::after_a_photon(3.0, 1.0, 0.02 * time)
        });
        let expected = mean.sum::<f64>() / 10.0;
        let off = (value - expected) / error;
        sum += off * off;
    }
    let first = delays.values()[0];
    println!(
        "chi² is {sum:.1} for 40 values, the first is {:.3}",
        first[1]
    );
    assert!(sum < 80.0 && first[1] < 0.1);
}

/// A photon that got out tells something. From a cat with an even number of photons it makes one with
/// an odd number.
#[test]
fn a_lost_photon_turns_the_cat_over() {
    let mut settings = AtomSettings::new(40, 0.0, 0.01);
    settings.leak = 0.2;
    let mut rng = Rng::new(6, 0);
    let middle = Complex::new(2.0, 0.0);
    let cat = LightState::Cat { middle, phase: 0.0 };
    let mut all = 0;
    for _ in 0..5 {
        let mut run = Run::new(settings, cat, LOW, &mut rng).expect("it makes sense");
        let mut lost = 0;
        for _ in 0..400 {
            lost += run.advance(&mut rng).mirror;
            let chances = run.light().chances();
            let odd: f64 = chances.iter().skip(1).step_by(2).sum();
            assert!((odd - (lost % 2) as f64).abs() < 1e-12);
        }
        assert!((run.light().purity() - 1.0).abs() < 1e-12);
        all += lost;
    }
    println!("{all} photons got out of 5 cats");
    assert!(all > 5);
}

#[test]
fn a_look_at_the_atom_decides_it() {
    let settings = AtomSettings::new(12, 1.0, 0.1);
    let mut rng = Rng::new(7, 0);
    let mut excited = 0;
    for _ in 0..400 {
        let mut run =
            Run::new(settings, LightState::Number(2), LOW, &mut rng).expect("it makes sense");
        for _ in 0..5 {
            run.advance(&mut rng);
        }
        // What the atom took is missing in the light.
        let found = run.look(&mut rng);
        excited += u32::from(found);
        assert!((run.facts().photons - if found { 1.0 } else { 2.0 }).abs() < 1e-12);
        assert!((run.light().purity() - 1.0).abs() < 1e-12);
    }
    // Down with two photons is the same swing as up with one.
    let expected = 1.0 - known::still_excited(1, 1.0, 0.0, 0.5);
    let found = f64::from(excited) / 400.0;
    println!("found excited {found:.3}, by formula {expected:.3}");
    assert!((found - expected).abs() < 0.1);
}

#[test]
fn settings_that_make_no_sense_are_refused() {
    let good = AtomSettings::new(4, 1.0, 0.1);
    for bad in [
        AtomSettings { levels: 0, ..good },
        AtomSettings { leak: -1.0, ..good },
        AtomSettings {
            time_step: 0.0,
            ..good
        },
        AtomSettings {
            drive: f64::NAN,
            ..good
        },
    ] {
        assert!(Mixture::new(bad, LightState::Number(0), LOW).is_err());
    }
}
