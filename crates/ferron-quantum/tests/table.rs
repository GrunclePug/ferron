//! Every ready table against its formula, and tables against states that are written out in full.

use std::f64::consts::{FRAC_PI_2, PI, SQRT_2};

use ferron_core::Rng;
use ferron_quantum::{
    Chances, Complex, Counts, Fock, Kind, Pair, Part, Table, TableError, When, bell, bomb,
    boson_sampler, correlation, delayed_choice, dip, eraser, fraction, ghz, many_bombs, one_photon,
    share, teleport,
};

fn set(table: &mut Table, name: &str, knob: usize, value: f64) {
    let part = table.named(name).expect("the table has this part");
    table.parts[part].kind.set(knob, value);
}

fn bits(table: &Table, chances: &Chances, names: &[&str]) -> u32 {
    let parts: Vec<usize> = names.iter().filter_map(|name| table.named(name)).collect();
    assert_eq!(parts.len(), names.len());
    chances.bits(&parts)
}

/// The largest and the smallest of a fringe tell how clear it is.
fn visibility(values: &[f64]) -> f64 {
    let high = values.iter().copied().fold(0.0, f64::max);
    let low = values.iter().copied().fold(1.0, f64::min);
    (high - low) / (high + low)
}

#[test]
fn chances_add_up_to_one() {
    for (name, table) in [
        ("one photon", one_photon()),
        ("delayed choice", delayed_choice()),
        ("eraser", eraser()),
        ("dip", dip()),
        ("bell", bell()),
        ("bomb", bomb()),
        ("many bombs", many_bombs(6)),
        ("ghz", ghz()),
        ("teleport", teleport(30.0)),
        ("sampler", boson_sampler()),
    ] {
        let chances = table.chances().expect(name);
        let mut worst: f64 = 0.0;
        for setting in 0..chances.settings {
            let total: f64 = chances.runs(setting).map(|(_, chance)| chance).sum();
            worst = worst.max((total - 1.0).abs());
        }
        println!(
            "{name}: {} detectors, {} settings, off by {worst:.1e}",
            chances.detectors.len(),
            chances.settings
        );
        assert!(worst < 1e-12);
    }
}

#[test]
fn one_photon_interferes_and_never_clicks_twice() {
    let mut table = one_photon();
    for part in ["A", "B"] {
        set(&mut table, part, 0, 1.0);
    }
    let mut fringe = vec![];
    for step in 0..=36 {
        let angle = f64::from(step) * 10.0;
        set(&mut table, "phase", 0, angle);
        let chances = table.chances().expect("a small table");
        let [a, b] = ["A", "B"].map(|name| bits(&table, &chances, &[name]));
        let half = libm::cos(angle.to_radians() / 2.0);
        assert!((chances.of(0, a) - half * half).abs() < 1e-14);
        assert!((chances.of(0, b) - 1.0 + half * half).abs() < 1e-14);
        assert!(chances.of(0, a | b) < 1e-15);
        fringe.push(chances.of(0, a));
    }
    println!("visibility {}", visibility(&fringe));
    assert!(visibility(&fringe) > 1.0 - 1e-14);
}

#[test]
fn the_choice_decides_and_can_come_late() {
    let mut table = delayed_choice();
    for part in ["A", "B"] {
        set(&mut table, part, 0, 1.0);
    }
    for angle in [0.0, 70.0, 180.0] {
        set(&mut table, "phase", 0, angle);
        let chances = table.chances().expect("a small table");
        let a = bits(&table, &chances, &["A"]);
        let half = libm::cos(angle.to_radians() / 2.0);
        assert!((chances.of(0, a) - half * half).abs() < 1e-14);
        assert!((chances.of(1, a) - 0.5).abs() < 1e-14);
    }
}

#[test]
fn the_eraser_only_sorts() {
    let mut table = eraser();
    // For each of six sums: all of A, and A with C or D, for both choices.
    let mut fringes = vec![vec![]; 6];
    for step in 0..24 {
        set(&mut table, "phase", 0, f64::from(step) * 15.0);
        let chances = table.chances().expect("a small table");
        let [a, b, c, d] = ["A", "B", "C", "D"].map(|name| bits(&table, &chances, &[name]));
        for setting in 0..2 {
            let asked = |clicks: u32| clicks & a != 0;
            for (i, partner) in [0, c, d].into_iter().enumerate() {
                let given = |clicks: u32| clicks & (a | b) != 0 && clicks & partner == partner;
                let part = share(chances.runs(setting), given, asked);
                fringes[setting as usize * 3 + i].push(part.value);
            }
        }
        // The partner's light arrives last.
        let beams = table.beams(&[]);
        let when = |name: &str| {
            let part = table.named(name);
            let landing = beams.landings.iter().find(|l| Some(l.part) == part);
            landing.expect("light gets there").after
        };
        assert!(when("C") > when("A") && when("D") > when("B"));
    }
    let seen: Vec<f64> = fringes.iter().map(|fringe| visibility(fringe)).collect();
    println!(
        "visibility: asked for the way {:.3?}, erased {:.3?}",
        &seen[..3],
        &seen[3..]
    );
    for (seen, expected) in seen.iter().zip([0.0, 0.0, 0.0, 0.0, 1.0, 1.0]) {
        assert!((seen - expected).abs() < 1e-12);
    }
}

#[test]
fn two_photons_dip() {
    let mut table = dip();
    for part in ["A", "B"] {
        set(&mut table, part, 0, 1.0);
    }
    let mut worst: f64 = 0.0;
    for alike in [1.0, 0.7, 0.0] {
        table.alike = alike;
        for step in -10..=10 {
            let late = f64::from(step) * 0.3;
            set(&mut table, "delay", 0, late);
            let chances = table.chances().expect("a small table");
            let both = bits(&table, &chances, &["A", "B"]);
            let expected = 0.5 * (1.0 - alike * alike * libm::exp(-late * late));
            worst = worst.max((chances.of(0, both) - expected).abs());
        }
    }
    println!("the dip is off by {worst:.1e}");
    assert!(worst < 1e-14);
}

/// The sum of Clauser, Horne, Shimony and Holt, with its error.
fn chsh(table: &Table, chances: &Chances, counts: Option<&Counts>) -> [f64; 2] {
    let [a, b, c, d] = ["A", "B", "C", "D"].map(|name| bits(table, chances, &[name]));
    let mut sum = [0.0; 2];
    for setting in 0..4 {
        let observers = [[a, b], [c, d]];
        let part = match counts {
            Some(counts) => correlation(counts.runs(setting), &observers, 0),
            None => correlation(chances.runs(setting), &observers, 0),
        };
        // The right side's second angle with the left side's first one counts against it.
        let sign = if setting == 2 { -1.0 } else { 1.0 };
        sum[0] += sign * part.value;
        sum[1] += part.error * part.error;
    }
    [sum[0], libm::sqrt(sum[1])]
}

#[test]
fn pairs_break_bells_inequality() {
    let mut table = bell();
    let chances = table.chances().expect("a small table");
    let [exact, _] = chsh(&table, &chances, None);
    let mut counts = Counts::default();
    counts.draw(&chances, 200_000, &mut Rng::new(5, 0));
    let [seen, error] = chsh(&table, &chances, Some(&counts));
    println!("CHSH: exact {exact:.12}, counted {seen:.4} +- {error:.4}");
    assert!((exact - 2.0 * SQRT_2).abs() < 1e-13);
    assert!((seen - exact).abs() < 4.0 * error && error < 0.01);
    assert!(seen > 2.0 + 50.0 * error);
    // Photons that only agree by chance stay below 2.
    let source = table.named("source").expect("the table has a source");
    table.parts[source].kind = Kind::Crystal {
        pair: Pair::Plain,
        apart: 4,
        gain: 0.0,
    };
    let chances = table.chances().expect("a small table");
    let [plain, _] = chsh(&table, &chances, None);
    println!("without entanglement {plain:.4}");
    assert!(plain <= 2.0);
}

#[test]
fn bombs_are_found_without_touching_them() {
    let table = bomb();
    let chances = table.chances().expect("a small table");
    let [a, b, boom] = ["A", "B", "bomb"].map(|name| bits(&table, &chances, &[name]));
    for (setting, clicks, expected) in [
        (0, boom, 0.5),
        (0, a, 0.25),
        (0, b, 0.25),
        (1, a, 1.0),
        (1, b, 0.0),
    ] {
        assert!((chances.of(setting, clicks) - expected).abs() < 1e-14);
    }
    for rounds in 2..=6_u8 {
        let table = many_bombs(rounds);
        let chances = table.chances().expect("a small table");
        let [a, b] = ["A", "B"].map(|name| bits(&table, &chances, &[name]));
        let n = f64::from(rounds);
        let expected = libm::pow(libm::cos(FRAC_PI_2 / n), 2.0 * n);
        println!("{rounds} rounds: found {:.4}", chances.of(0, b));
        assert!((chances.of(0, b) - expected).abs() < 1e-14);
        assert!((chances.of(1, a) - 1.0).abs() < 1e-14);
    }
}

#[test]
fn three_photons_agree_where_they_cant() {
    let table = ghz();
    let chances = table.chances().expect("a small table");
    let [t, a, b, c, d, e, f] =
        ["T", "A", "B", "C", "D", "E", "F"].map(|name| bits(&table, &chances, &[name]));
    let mut sum = 0.0;
    for setting in 0..8_u32 {
        let part = correlation(chances.runs(setting), &[[a, b], [c, d], [e, f]], t);
        println!(
            "{setting:03b}: {:+.6}, in {:.4} of all pulses",
            part.value, part.of
        );
        let expected = match setting.count_ones() {
            0 => 1.0,
            2 => -1.0,
            _ => 0.0,
        };
        assert!((part.value - expected).abs() < 1e-12);
        // Half of all pulses send one photon each way, and half of those tell with T.
        assert!((part.of - 0.25 * libm::pow(0.9, 4.0)).abs() < 1e-12);
        sum += expected * part.value;
    }
    assert!((sum - 4.0).abs() < 1e-12);
}

#[test]
fn a_polarisation_arrives_somewhere_else() {
    for angle in [0.0, 22.5, 45.0, 71.0, 90.0] {
        for late in [0.0, 0.8] {
            let mut table = teleport(angle);
            let delay = Part::new([5, 8], Kind::Delay { length: late });
            table.put(delay);
            let chances = table.chances().expect("a small table");
            let [a, b, c, d, e, f] =
                ["A", "B", "C", "D", "E", "F"].map(|name| bits(&table, &chances, &[name]));
            let sorted = |sets: [u32; 2]| {
                share(
                    chances.runs(0),
                    |clicks| sets.contains(&(clicks & (a | b | c | d))) && clicks & (e | f) != 0,
                    |clicks| clicks & e != 0,
                )
            };
            let first = sorted([a | d, b | c]);
            let second = sorted([a | b, c | d]);
            println!(
                "{angle}°, late by {late}: arrives with {:.4} and {:.4}",
                first.value, second.value
            );
            // What is left is as good as the photons are alike.
            let same = libm::exp(-late * late);
            let (sin, cos) = libm::sincos(2.0 * angle.to_radians());
            let guess = 0.5 * (1.0 + cos * cos + sin * sin * same);
            assert!((first.value - guess).abs() < 1e-12);
            assert!((second.value - guess).abs() < 1e-12);
            let both = (first.of + second.of) / libm::pow(0.9, 3.0);
            assert!(
                (both - 0.5).abs() < 1e-12,
                "half of all pulses work: {both}"
            );
        }
    }
}

#[test]
fn news_from_the_future_are_an_error() {
    let mut table = teleport(20.0);
    let news = table.named("news").expect("the table has this part");
    let last = ["E", "F"].map(|name| table.named(name).expect("the table has this part"));
    let when = When::Clicks {
        watched: last.to_vec(),
        sets: vec![vec![last[0]]],
    };
    table.parts[news].other = Some((Kind::HalfWave { angle: 30.0 }, when));
    assert_eq!(table.chances(), Err(TableError::TooEarly));
}

/// The sampler with states written out, for photons that are all alike.
#[test]
fn a_sampler_gives_the_chances_of_its_state() {
    let table = boson_sampler();
    let chances = table.chances().expect("a small table");
    let columns = [8, 11, 14, 17];
    let rows = [4, 7, 10, 13];
    // Modes 0 to 3 are rows, 4 to 7 are columns.
    let mut state = Fock::sum(8, &[(Complex::ONE, &[0, 1, 4, 5])]);
    for (i, x) in columns.into_iter().enumerate() {
        for (j, y) in rows.into_iter().enumerate() {
            let part = table.part_at([x, y]).map(|part| table.parts[part].kind);
            let Some(Kind::Splitter { reflects }) = part else {
                panic!("there is a splitter");
            };
            state.split([j, 4 + i], reflects);
            if let Some(part) = table.part_at([x + 1, y])
                && let Kind::Phase { angle } = table.parts[part].kind
            {
                state.shift(j, angle.to_radians());
            }
        }
    }
    for mode in 0..8 {
        state.lose(mode, 0.9);
    }
    let order: Vec<u32> = ["A", "B", "C", "D", "E", "F", "G", "H"]
        .map(|name| bits(&table, &chances, &[name]))
        .to_vec();
    let mut worst: f64 = 0.0;
    for (clicks, chance) in chances.runs(0) {
        let slow = state.chance(|photons| {
            (0..8).all(|mode| (photons[mode] > 0) == (clicks & order[mode] != 0))
        });
        worst = worst.max((slow - chance).abs());
    }
    println!(
        "256 chances are off by {worst:.1e}, state {}",
        state.total()
    );
    assert!(worst < 1e-14);
}

/// Photons that can be told apart go through like balls, each for itself.
#[test]
fn photons_that_differ_dont_meet() {
    let mut table = boson_sampler();
    table.alike = 0.0;
    let chances = table.chances().expect("a small table");
    let sources: Vec<usize> = (0..table.parts.len())
        .filter(|i| table.parts[*i].kind.shines())
        .collect();
    // Which clicks each photon alone gives, and those of all of them together.
    let mut together = vec![0.0; 256];
    together[0] = 1.0;
    for source in &sources {
        let mut alone = table.clone();
        for other in sources.iter().filter(|other| *other != source) {
            alone.parts[*other].kind = Kind::Gap;
        }
        let alone = alone.chances().expect("a small table");
        let mut next = vec![0.0; 256];
        for (before, chance) in together.iter().enumerate() {
            for (clicks, more) in alone.runs(0) {
                next[before | clicks as usize] += chance * more;
            }
        }
        together = next;
    }
    let worst = chances
        .runs(0)
        .map(|(clicks, chance)| (together[clicks as usize] - chance).abs())
        .fold(0.0, f64::max);
    println!("balls are off by {worst:.1e}");
    assert!(worst < 1e-14);
}

/// Drawn clicks have the chances they are drawn from.
#[test]
fn clicks_are_drawn_from_their_chances() {
    let table = boson_sampler();
    let chances = table.chances().expect("a small table");
    let pulses = 400_000;
    let mut counts = Counts::default();
    counts.draw(&chances, pulses, &mut Rng::new(21, 0));
    // The sum of squared errors, each in units of what is expected for it.
    let [mut sum, mut free] = [0.0, -1.0];
    for (clicks, chance) in chances.runs(0) {
        let expected = chance * f64::from(pulses);
        let seen = counts.runs(0).find(|(set, _)| *set == clicks);
        let seen = seen.map_or(0.0, |(_, count)| count);
        if expected < 5.0 {
            assert!(seen < 25.0, "{clicks:b} has a chance of {chance}");
            continue;
        }
        sum += (seen - expected) * (seen - expected) / expected;
        free += 1.0;
    }
    println!("chi squared is {sum:.1} for {free} sets of clicks");
    assert!((sum - free).abs() < 4.0 * libm::sqrt(2.0 * free));
}

/// Light with photons that nobody counted, against states that are cut off at many photons.
#[test]
fn lasers_and_lamps_have_their_statistics() {
    let detector = |efficiency, dark| Kind::Detector { efficiency, dark };
    let source = |kind| {
        let mut table = Table::new([12, 8]);
        table.put(Part::new([1, 3], kind));
        table.put(Part::new([5, 3], Kind::Splitter { reflects: 0.5 }).turned(2));
        table.put(Part::new([9, 3], detector(0.8, 0.01)).named("A"));
        table.put(Part::new([5, 6], detector(0.8, 0.01)).named("B"));
        let chances = table.chances().expect("a small table");
        let [a, b] = ["A", "B"].map(|name| bits(&table, &chances, &[name]));
        let one = chances.of(0, a) + chances.of(0, a | b);
        (one, chances.of(0, a | b), chances.of(0, 0))
    };
    let mean = 1.7;
    let angle = 0.0;
    // Half of the light with an efficiency of 0.8.
    let seen = 0.4 * mean;
    let quiet = 0.99;
    let laser = source(Kind::Laser { mean, angle });
    let one = 1.0 - quiet * libm::exp(-seen);
    println!("laser: one {:.6}, both {:.6}", laser.0, laser.1);
    assert!((laser.0 - one).abs() < 1e-14 && (laser.1 - one * one).abs() < 1e-14);
    let lamp = source(Kind::Lamp { mean, angle });
    let none = quiet * quiet / (1.0 + 2.0 * seen);
    println!("lamp: one {:.6}, both {:.6}", lamp.0, lamp.1);
    assert!((lamp.0 - 1.0 + quiet / (1.0 + seen)).abs() < 1e-14);
    assert!((lamp.2 - none).abs() < 1e-14);
    // Weak light shows how photons come: in pairs from a lamp, alone from a single photon source.
    let mut together = vec![];
    for kind in [
        Kind::Lamp { mean: 1e-3, angle },
        Kind::Laser { mean: 1e-3, angle },
        Kind::Photon { angle },
    ] {
        let mut table = Table::new([12, 8]);
        table.put(Part::new([1, 3], kind));
        table.put(Part::new([5, 3], Kind::Splitter { reflects: 0.5 }).turned(2));
        table.put(Part::new([9, 3], detector(1.0, 0.0)));
        table.put(Part::new([5, 6], detector(1.0, 0.0)));
        let chances = table.chances().expect("a small table");
        let one = chances.of(0, 1) + chances.of(0, 3);
        together.push(chances.of(0, 3) / (one * one));
    }
    println!("g2(0) of a lamp, a laser and single photons: {together:.4?}");
    for (g, expected) in together.iter().zip([2.0, 1.0, 0.0]) {
        assert!((g - expected).abs() < 2e-3);
    }
}

/// Everything at once: a photon, a laser and heat with losses, compared with a sum over states with
/// up to 24 photons.
#[test]
fn mixed_light_agrees_with_states_that_are_written_out() {
    let mut table = Table::new([16, 12]);
    let [laser, heat, angle] = [0.6, 0.3, 0.0];
    // All light meets at the same time.
    table.put(Part::new([6, 4], Kind::Photon { angle }));
    table.put(Part::new([10, 4], Kind::Splitter { reflects: 0.3 }).turned(2));
    table.put(Part::new([10, 0], Kind::Laser { mean: laser, angle }).turned(4));
    table.put(Part::new([10, 8], Kind::Splitter { reflects: 0.6 }).turned(2));
    table.put(Part::new([2, 8], Kind::Lamp { mean: heat, angle }));
    table.put(Part::new([10, 6], Kind::Phase { angle: 50.0 }));
    let detector = Kind::Detector {
        efficiency: 0.7,
        dark: 0.0,
    };
    let ends = [[14, 4], [14, 8], [10, 11]].map(|at| table.put(Part::new(at, detector)));
    let chances = table.chances().expect("a small table");
    let bit = ends.map(|part| chances.bits(&[part]));

    // The laser as a sum of numbers of photons, the lamp as a mix of them.
    let most = 9_usize;
    let mut slow = [0.0; 8];
    for hot in 0..most {
        let weight = libm::pow(heat / (1.0 + heat), hot as f64) / (1.0 + heat);
        let products: Vec<(Complex, Vec<usize>)> = (0..most)
            .map(|cold| {
                // A product of n photons has the length of the root of n!.
                let several: f64 = (1..=cold).map(|i| i as f64).product();
                let amplitude = libm::pow(laser, 0.5 * cold as f64) / several;
                let mut photons = vec![0];
                photons.extend(vec![1; cold]);
                photons.extend(vec![2; hot]);
                (amplitude.into(), photons)
            })
            .collect();
        let products: Vec<(Complex, &[usize])> = products
            .iter()
            .map(|(a, photons)| (*a, &photons[..]))
            .collect();
        let mut state = Fock::sum(3, &products);
        state.split([0, 1], 0.3);
        state.shift(1, 50_f64.to_radians());
        state.split([1, 2], 0.6);
        for mode in 0..3 {
            state.lose(mode, 0.7);
        }
        for (clicks, sum) in slow.iter_mut().enumerate() {
            // Mode 1 goes up, mode 2 to the right.
            let set = |photons: &[u8]| {
                [0, 2, 1]
                    .into_iter()
                    .enumerate()
                    .all(|(i, mode)| (photons[mode] > 0) == (clicks >> i & 1 == 1))
            };
            *sum += weight * state.chance(set);
        }
    }
    let mut worst: f64 = 0.0;
    for (clicks, slow) in slow.iter().enumerate() {
        let set: u32 = (0..3)
            .filter(|i| clicks >> i & 1 == 1)
            .map(|i| bit[i])
            .sum();
        worst = worst.max((chances.of(0, set) - slow).abs());
    }
    println!(
        "mixed light is off by {worst:.1e}, sum {}",
        slow.iter().sum::<f64>()
    );
    assert!(worst < 3e-6);
}

#[test]
fn polarisers_follow_malus_and_plates_turn() {
    let mut table = Table::new([16, 5]);
    table.put(Part::new([0, 2], Kind::Photon { angle: 20.0 }));
    table.put(Part::new([2, 2], Kind::HalfWave { angle: 35.0 }));
    // Two quarter waves are a half wave.
    table.put(Part::new([4, 2], Kind::QuarterWave { angle: -10.0 }));
    table.put(Part::new([6, 2], Kind::QuarterWave { angle: -10.0 }));
    table.put(Part::new([8, 2], Kind::Polariser { angle: 13.0 }));
    table.put(Part::new([10, 2], Kind::Filter { passes: 0.7 }));
    let detector = Kind::Detector {
        efficiency: 0.5,
        dark: 0.0,
    };
    table.put(Part::new([12, 2], detector));
    let chances = table.chances().expect("a small table");
    // 20° mirrored at 35° is 50°, and at -10° that is -70°.
    let cos = libm::cos((13.0 + 70.0) * PI / 180.0);
    assert!((chances.of(0, 1) - 0.35 * cos * cos).abs() < 1e-14);
}

#[test]
fn a_ring_stores_light() {
    // Three mirrors and a splitter: light goes around for a long time. With packets much longer
    // than the ring, the waves of all rounds add up.
    for (coherence, reflects) in [(0.01, 0.5), (3e4, 0.5)] {
        let mut table = Table::new([14, 10]);
        table.coherence = coherence;
        table.put(Part::new([1, 2], Kind::Photon { angle: 0.0 }));
        table.put(Part::new([4, 2], Kind::Splitter { reflects }).turned(2));
        table.put(Part::new([4, 6], Kind::Mirror).turned(6));
        table.put(Part::new([4, 6], Kind::Mirror).turned(2));
        table.put(Part::new([8, 6], Kind::Mirror).turned(6));
        table.put(Part::new([8, 2], Kind::Splitter { reflects }).turned(2));
        let detector = Kind::Detector {
            efficiency: 1.0,
            dark: 0.0,
        };
        table.put(Part::new([12, 2], detector));
        table.put(Part::new([8, 9], detector));
        let chances = table.chances().expect("a small table");
        let total: f64 = chances.runs(0).map(|(_, chance)| chance).sum();
        assert!((total - 1.0).abs() < 1e-12);
    }
}

#[test]
fn too_much_is_an_error() {
    let mut table = Table::new([40, 40]);
    for x in 0..15 {
        let detector = Kind::Detector {
            efficiency: 1.0,
            dark: 0.0,
        };
        table.put(Part::new([x, 0], detector));
    }
    assert_eq!(table.chances(), Err(TableError::Detectors(15)));
    let mut table = Table::new([40, 40]);
    for x in 0..11 {
        table.put(Part::new([x, 0], Kind::Photon { angle: 0.0 }).turned(4));
    }
    assert_eq!(table.chances(), Err(TableError::Photons(11)));
}

#[test]
fn the_same_seed_gives_the_same_clicks() {
    let table = teleport(30.0);
    let chances = table.chances().expect("a small table");
    let count = |seed| {
        let mut counts = Counts::default();
        counts.draw(&chances, 5000, &mut Rng::new(seed, 0));
        counts
    };
    assert_eq!(count(7), count(7));
    assert_ne!(count(7), count(8));
    let mut rng = Rng::new(3, 0);
    let mean = (0..10_000).map(|_| fraction(&mut rng)).sum::<f64>() / 1e4;
    assert!((mean - 0.5).abs() < 4.0 * 0.0029);
}
