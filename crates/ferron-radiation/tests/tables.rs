//! What matter does to particles on average, against published tables.
//!
//! The numbers to compare with are from NIST (XCOM 1.5, ESTAR and PSTAR) and from the Particle Data
//! Group (muons, 2024).

use ferron_radiation::{
    Body, Kind, Matter, Space, collisions, hard_hits, klein_nishina, klein_nishina_at, loss,
    muon_light, range, soft_collisions,
};

fn off(ours: f64, theirs: f64) -> f64 {
    ours / theirs - 1.0
}

/// Print a line, and say if it is close enough.
fn compare(what: &str, ours: f64, theirs: f64, limit: f64) -> bool {
    let off = off(ours, theirs);
    println!(
        "{what}: {ours:.4} instead of {theirs:.4}, {:+.2}%",
        100.0 * off
    );
    off.abs() < limit
}

/// Per gram and square centimetre instead of per metre.
fn mass(matter: &Matter, a_metre: f64) -> f64 {
    a_metre / (100.0 * matter.density)
}

/// NIST takes 75 eV for the mean excitation energy of water, and the Particle Data Group 79.7 eV, which
/// is what `Matter::water` has. That makes a difference of 1%.
fn water_of_nist() -> Matter {
    let c = 3.5017 + 2.0 * libm::log(75.0 / 79.7);
    Matter::molecule("water", 1.0, &[(1, 2.0), (8, 1.0)], 75.0)
        .expect("it is water")
        .with_screening([0.0912, 3.4773, 0.24, 2.8004, c, 0.0])
}

#[test]
fn photons_get_as_far_as_nist_says() {
    let energies = [0.01, 0.03, 0.1, 0.5, 1.0, 10.0, 100.0, 1e3, 1e4];
    let known = [
        (
            Matter::water(),
            [
                5.330, 0.3755, 0.1707, 0.09686, 0.07072, 0.02220, 0.01727, 0.02021, 0.02112,
            ],
        ),
        (
            Matter::lead(),
            [
                130.6, 30.32, 5.549, 0.1613, 0.07102, 0.04973, 0.09310, 0.1146, 0.1190,
            ],
        ),
        (
            Matter::sodium_iodide(),
            [
                140.0, 7.358, 1.669, 0.09497, 0.05881, 0.03723, 0.06297, 0.07755, 0.08072,
            ],
        ),
        (
            Matter::iron(),
            [
                170.7, 8.177, 0.3718, 0.08415, 0.05995, 0.02994, 0.04329, 0.05327, 0.05553,
            ],
        ),
    ];
    let mut wrong = 0;
    for (matter, values) in known {
        for (energy, value) in energies.into_iter().zip(values) {
            let what = format!("{} at {energy} MeV [cm²/g]", matter.name);
            // Both tables are uncertain by 1 to 2% below 100 keV, and by 3% to 5% at 10 keV.
            let limit = if energy < 0.1 { 0.035 } else { 0.015 };
            wrong += u32::from(!compare(&what, matter.attenuation(energy), value, limit));
        }
    }
    assert_eq!(wrong, 0);
}

#[test]
fn electrons_lose_what_nist_says() {
    // Energy, losses to atoms and to light [MeV cm²/g], and the range [g/cm²].
    let water = [
        [0.01, 22.56, 0.003898, 2.515e-4],
        [0.1, 4.115, 0.004228, 0.01431],
        [1.0, 1.849, 0.0128, 0.4367],
        [10.0, 1.968, 0.1814, 4.975],
        [100.0, 2.202, 2.434, 32.58],
        [1000.0, 2.400, 26.79, 100.2],
    ];
    let lead = [
        [1.0, 0.9939, 0.129, 0.7843],
        [10.0, 1.201, 1.206, 6.133],
        [100.0, 1.423, 14.36, 18.94],
        [1000.0, 1.583, 153.9, 33.73],
    ];
    let salt = [[1.0, 1.167, 0.07189, 0.6892], [10.0, 1.374, 0.7876, 6.122]];
    let mut wrong = 0;
    for (matter, rows) in [
        (water_of_nist(), &water[..]),
        (Matter::lead(), &lead),
        (Matter::sodium_iodide(), &salt),
    ] {
        for &[energy, atoms, light, far] in rows {
            let name = format!("{} at {energy} MeV", matter.name);
            let kind = Kind::Electron;
            let ours = mass(&matter, collisions(&matter, kind, energy));
            wrong += u32::from(!compare(&format!("{name}, atoms"), ours, atoms, 0.012));
            let ours = mass(&matter, matter.braking(energy).0);
            wrong += u32::from(!compare(&format!("{name}, light"), ours, light, 0.03));
            let ours = range(&matter, kind, energy) * 100.0 * matter.density;
            wrong += u32::from(!compare(&format!("{name}, range"), ours, far, 0.015));
        }
    }
    assert_eq!(wrong, 0);
}

#[test]
fn protons_and_muons_lose_what_others_say() {
    let mut wrong = 0;
    // Energy, loss and range of protons.
    let water = [
        [10.0, 45.67, 0.1230],
        [100.0, 7.289, 7.718],
        [1000.0, 2.211, 325.4],
    ];
    let lead = [
        [10.0, 17.79, 0.3528],
        [100.0, 3.552, 16.52],
        [1000.0, 1.186, 621.7],
    ];
    let muons = [
        [100.0, 2.256, 31.24],
        [1e3, 2.0988, 473.2],
        [1e4, 2.4966, 4279.0],
        [1e5, 3.009, 3.642e4],
        [1e6, 6.003, 2.433e5],
    ];
    let muons_in_lead = [
        [100.0, 1.215, 59.43],
        [1e3, 1.272, 816.5],
        [1e4, 1.683, 6691.0],
        [1e5, 3.126, 4.5e4],
        [1e6, 18.53, 1.505e5],
    ];
    for (kind, matter, rows) in [
        (Kind::Proton, water_of_nist(), &water[..]),
        (Kind::Proton, Matter::lead(), &lead),
        (Kind::Muon, Matter::water(), &muons),
        (Kind::Muon, Matter::lead(), &muons_in_lead),
    ] {
        for &[energy, slowed, far] in rows {
            let name = format!("{kind:?} in {} at {energy} MeV", matter.name);
            let ours = mass(&matter, loss(&matter, kind, energy));
            wrong += u32::from(!compare(&name, ours, slowed, 0.016));
            let ours = range(&matter, kind, energy) * 100.0 * matter.density;
            wrong += u32::from(!compare(&format!("{name}, range"), ours, far, 0.02));
        }
    }
    let water = Matter::water();
    let light: f64 = muon_light(&water, 1e6).iter().sum();
    wrong += u32::from(!compare("light of muons", mass(&water, light), 2.958, 0.01));
    assert_eq!(wrong, 0);
}

/// Hard hits and the steady loss without them add up to the whole loss.
#[test]
fn hard_hits_are_missing_from_the_steady_loss() {
    let water = Matter::water();
    for kind in [Kind::Electron, Kind::Positron, Kind::Muon, Kind::Proton] {
        for energy in [2.0, 30.0, 800.0] {
            // Integrate the number of hits above each energy.
            let cut = 0.02;
            let hardest = {
                let mut top = energy;
                while hard_hits(&water, kind, energy, 0.999 * top) == 0.0 {
                    top *= 0.999;
                }
                top
            };
            if hardest < 2.0 * cut {
                continue;
            }
            let steps = 4000;
            let ratio = libm::log(hardest / cut);
            let at = |i: usize| cut * libm::exp(ratio * i as f64 / steps as f64);
            let hits = |cut: f64| hard_hits(&water, kind, energy, cut);
            let sum: f64 = (0..steps)
                .map(|i| (hits(at(i)) - hits(at(i + 1))) * 0.5 * (at(i) + at(i + 1)))
                .sum();
            let whole = collisions(&water, kind, energy);
            let steady = soft_collisions(&water, kind, energy, cut);
            assert!(
                compare(
                    &format!("{kind:?} at {energy} MeV"),
                    steady + sum,
                    whole,
                    0.004
                ),
                "{steady} + {sum}"
            );
        }
    }
}

#[test]
fn radiation_lengths_are_those_of_the_particle_data_group() {
    let known = [
        (Matter::water(), 36.08),
        (Matter::lead(), 6.37),
        (Matter::iron(), 13.84),
        (Matter::aluminium(), 24.01),
        (Matter::tungsten(), 6.76),
        (Matter::lead_tungstate(), 7.39),
        (Matter::sodium_iodide(), 9.49),
        (Matter::liquid_hydrogen(), 63.04),
        (Matter::air(1.205e-3), 36.62),
        (Matter::scintillating_plastic(), 43.90),
        (Matter::quartz(), 27.05),
    ];
    for (matter, value) in known {
        let what = format!("{} [g/cm²]", matter.name);
        assert!(compare(&what, matter.radiation_length(), value, 0.012));
    }
    // Critical energies of Rossi's kind, for electrons.
    assert!(compare(
        "water",
        Matter::water().critical_energy(),
        78.33,
        0.02
    ));
    assert!(compare(
        "lead",
        Matter::lead().critical_energy(),
        7.43,
        0.02
    ));
}

#[test]
fn free_electrons_are_as_large_as_klein_and_nishina_say() {
    for energy in [1e-4, 0.01, 0.511, 5.0, 100.0] {
        let steps = 200_000;
        let sum: f64 = (0..steps)
            .map(|i| {
                let cos = -1.0 + 2.0 * (f64::from(i) + 0.5) / f64::from(steps);
                klein_nishina_at(energy, cos)
            })
            .sum();
        let whole = sum * 4.0 * std::f64::consts::PI / f64::from(steps);
        assert!(compare(
            &format!("{energy} MeV [barn]"),
            klein_nishina(energy),
            whole,
            1e-4
        ));
        if energy > 0.4 {
            // At high energies the electrons of water are free. This compares with the library.
            let water = Matter::water();
            let ours = 0.55509 * 0.602_214 * klein_nishina(energy);
            let theirs = mass(&water, water.photon_rates(energy)[1]);
            assert!(compare("water [cm²/g]", ours, theirs, 0.012));
        }
    }
}

#[test]
fn wrong_things_are_refused() {
    assert!(Matter::new("nothing", 1.0, &[], 0.0).is_err());
    assert!(Matter::new("too heavy", 1.0, &[(93, 1.0)], 0.0).is_err());
    assert!(Matter::molecule("too light", 1.0, &[(0, 1.0)], 0.0).is_err());
    assert!(Matter::new("empty", 0.0, &[(1, 1.0)], 0.0).is_err());
    assert!(Matter::new("strange", 1.0, &[(1, f64::NAN)], 0.0).is_err());
    assert!(Space::new(vec![Matter::water()], vec![]).is_err());
    assert!(Space::new(vec![Matter::water()], vec![Body::ball(1, 1.0)]).is_err());
    assert!(Space::new(vec![Matter::water()], vec![Body::ball(0, 0.0)]).is_err());
}
