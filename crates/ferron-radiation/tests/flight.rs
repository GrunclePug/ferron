//! Particles that fly, one by one, against formulas and measurements.

use ferron_radiation::{
    Body, Cuts, Dice, ELECTRON, Flight, Kind, Ledger, Matter, Particle, Space, Step, Watcher,
    compton, compton_edge, compton_share, highland, histories, klein_nishina, klein_nishina_at,
    range,
};

const X: [f64; 3] = [1.0, 0.0, 0.0];

fn particle(kind: Kind, energy: f64) -> Particle {
    Particle {
        kind,
        at: [0.0; 3],
        along: X,
        energy,
        time: 0.0,
    }
}

/// Endless matter, for practical purposes.
fn endless(matter: Matter) -> Space {
    Space::new(vec![matter], vec![Body::block(0, [1e6; 3])]).expect("it is one block")
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Everything ends up somewhere, for all kinds, in 3D and flat, with and without a field.
#[test]
fn no_energy_is_lost() {
    let mut worst = 0.0_f64;
    for flat in [false, true] {
        for (i, kind) in [
            Kind::Photon,
            Kind::Electron,
            Kind::Positron,
            Kind::Muon,
            Kind::AntiMuon,
            Kind::Pion,
            Kind::AntiPion,
            Kind::Proton,
        ]
        .into_iter()
        .enumerate()
        {
            let mut space = Space::new(
                vec![Matter::water(), Matter::lead(), Matter::air(1.2e-3)],
                vec![
                    Body::block(2, [2.0; 3]),
                    Body::ball(0, 1.0),
                    Body::tube(1, 0.1, 0.4).at([0.4, 0.05, 0.0]),
                ],
            )
            .unwrap()
            .with_field([0.0, 0.0, 1.5]);
            space.flat = flat;
            let cuts = Cuts {
                shower: 400.0,
                ..Default::default()
            };
            for energy in [0.7, 60.0, 900.0] {
                let mut steps: Vec<Step> = vec![];
                let start = [particle(kind, energy)];
                let ledger = Flight::run(&space, cuts, &start, [3, i as u64], &mut steps).unwrap();
                worst = worst.max(ledger.off().abs() / ledger.started);
                // The steps say the same.
                let kept: f64 = steps.iter().map(|step| step.kept).sum();
                assert!(
                    kept <= ledger.kept.iter().sum::<f64>() * (1.0 + 1e-9),
                    "{kind:?}"
                );
                assert!(!flat || steps.iter().all(|step| step.to[2] == 0.0));
                for step in &steps {
                    assert!(step.time[1] >= step.time[0] && step.energy[1] <= step.energy[0]);
                    let far = (0..3)
                        .map(|i| (step.to[i] - step.from[i]) * (step.to[i] - step.from[i]))
                        .sum::<f64>()
                        .sqrt();
                    let fastest = (step.time[1] - step.time[0]) * 0.299_792_458;
                    assert!(
                        far <= fastest * (1.0 + 1e-9) + 1e-12,
                        "faster than light: {step:?}"
                    );
                }
            }
        }
    }
    println!("off by {worst:e} of the energy at most");
    assert!(worst < 1e-12);
}

/// Adds up how far a particle went along its way, and where it ended.
#[derive(Default)]
struct Ways {
    long: Vec<f64>,
    ends: Vec<[f64; 3]>,
}

impl Watcher for Ways {
    fn step(&mut self, step: &Step) {
        if step.track != 0 {
            return;
        }
        if step.time[0] == 0.0 {
            self.long.push(0.0);
            self.ends.push([0.0; 3]);
        }
        let last = self.long.len() - 1;
        self.long[last] += (0..3)
            .map(|i| (step.to[i] - step.from[i]) * (step.to[i] - step.from[i]))
            .sum::<f64>()
            .sqrt();
        self.ends[last] = step.to;
    }
}

fn ways(space: &Space, cuts: Cuts, start: Particle, count: u64) -> Ways {
    let mut all = Ways::default();
    for (some, _) in histories(
        space,
        cuts,
        |_, _| vec![start],
        |_| Ways::default(),
        count,
        16,
        5,
    )
    .expect("cuts are fine")
    {
        all.long.extend(some.long);
        all.ends.extend(some.ends);
    }
    all
}

/// Particles that lose their energy in steps of all sizes get as far as those that lose the mean.
#[test]
fn particles_get_as_far_as_their_range() {
    for (kind, energy, matter, limit) in [
        (Kind::Electron, 1.0, Matter::water(), 0.03),
        (Kind::Electron, 10.0, Matter::water(), 0.03),
        (Kind::Muon, 1000.0, Matter::water(), 0.01),
        (Kind::Proton, 150.0, Matter::water(), 0.01),
        (Kind::Pion, 100.0, Matter::liquid_hydrogen(), 0.01),
    ] {
        let expected = range(&matter, kind, energy);
        let space = endless(matter);
        let cuts = Cuts {
            charged: 0.01,
            ..Default::default()
        };
        let found = ways(&space, cuts, particle(kind, energy), 600);
        let long = mean(&found.long);
        println!(
            "{kind:?} with {energy} MeV: {:.5} m on average, the formula says {:.5} m, {:+.2}%",
            long,
            expected,
            100.0 * (long / expected - 1.0)
        );
        assert!((long / expected - 1.0).abs() < limit);
    }
}

/// Catches what comes out at the other side of a plate.
#[derive(Default)]
struct Behind {
    angles: Vec<f64>,
}

impl Watcher for Behind {
    fn step(&mut self, step: &Step) {
        if step.track == 0 && step.body == 0 && step.to[0] > 1.0 && step.from[0] < 1.0 {
            // Angles seen from one side.
            let dx = step.to[0] - step.from[0];
            self.angles
                .extend([1, 2].map(|i| libm::atan((step.to[i] - step.from[i]) / dx)));
        }
    }
}

/// Turns by a plate against Highland's formula, which measurements agree with to 11%.
#[test]
fn plates_turn_particles_as_highland_says() {
    let nothing = || Matter::new("almost nothing", 1e-12, &[(1, 1.0)], 0.0).unwrap();
    for (kind, energy, matter, lengths) in [
        (Kind::Muon, 1000.0, Matter::lead(), 1.0),
        (Kind::Muon, 1000.0, Matter::water(), 0.1),
        (Kind::Proton, 160.0, Matter::water(), 0.05),
        (Kind::Electron, 100.0, Matter::water(), 0.01),
        (Kind::Electron, 50.0, Matter::lead(), 0.01),
    ] {
        let thick = lengths * matter.shower_length();
        let expected = highland(&matter, kind, energy, thick);
        let name = matter.name.clone();
        let space = Space::new(
            vec![nothing(), matter],
            vec![
                Body::block(0, [1e4; 3]),
                Body::block(1, [0.5 * thick, 1e3, 1e3]).at([0.5 * thick, 0.0, 0.0]),
            ],
        )
        .unwrap();
        let cuts = Cuts {
            hit: 1.0,
            loss: 0.02,
            ..Default::default()
        };
        let mut angles: Vec<f64> = vec![];
        for (some, _) in histories(
            &space,
            cuts,
            |_, _| vec![particle(kind, energy)],
            |_| Behind::default(),
            6000,
            100,
            2,
        )
        .unwrap()
        {
            angles.extend(some.angles);
        }
        let mut sizes: Vec<f64> = angles.iter().map(|a| a.abs()).collect();
        sizes.sort_by(f64::total_cmp);
        let most = sizes[(0.98 * sizes.len() as f64) as usize];
        let inside: Vec<f64> = sizes.iter().filter(|a| **a < most).map(|a| a * a).collect();
        // Highland fits a bell curve to the middle 98%. Cut off there, one has a smaller spread.
        let spread = (mean(&inside) / 0.8740).sqrt();
        println!(
            "{kind:?} with {energy} MeV through {lengths} radiation lengths of {name}: \
             {:.3} mrad, Highland {:.3} mrad, {:+.1}%",
            1e3 * spread,
            1e3 * expected,
            100.0 * (spread / expected - 1.0)
        );
        assert!((spread / expected - 1.0).abs() < 0.11);
    }
}

/// Counts what photons do first.
#[derive(Default)]
struct First {
    far: Vec<f64>,
}

impl Watcher for First {
    fn step(&mut self, step: &Step) {
        if step.track == 0 && step.time[0] == 0.0 {
            self.far.push(step.to[0]);
        }
    }
}

#[test]
fn photons_go_as_far_as_their_mean_free_path() {
    for (matter, energy) in [
        (Matter::water(), 0.06),
        (Matter::sodium_iodide(), 0.662),
        (Matter::lead(), 5.0),
    ] {
        let expected = 1.0 / matter.photon_rates(energy).iter().sum::<f64>();
        let space = endless(matter);
        let mut far = vec![];
        for (some, _) in histories(
            &space,
            Cuts::default(),
            |_, _| vec![particle(Kind::Photon, energy)],
            |_| First::default(),
            40_000,
            500,
            4,
        )
        .unwrap()
        {
            far.extend(some.far);
        }
        let found = mean(&far);
        println!("{energy} MeV: {found:.5} m, the table says {expected:.5} m");
        // Three standard deviations are 1.5%.
        assert!((found / expected - 1.0).abs() < 0.015);
        // It is an exponential: 1 / e of them get further than the mean.
        let share = far.iter().filter(|x| **x > expected).count() as f64 / far.len() as f64;
        assert!((share - 0.36788).abs() < 0.0075, "{share}");
    }
}

#[test]
fn photons_turn_as_klein_and_nishina_say() {
    let mut dice = Dice::new(7, 7);
    for energy in [0.03, 0.662, 10.0] {
        const BINS: usize = 20;
        const COUNT: usize = 400_000;
        let mut bins = [0_u32; BINS];
        for _ in 0..COUNT {
            let (cos, left) = compton(energy, &mut dice);
            assert!((left / energy - compton_share(energy, cos)).abs() < 1e-12);
            bins[(((cos + 1.0) * 0.5 * BINS as f64) as usize).min(BINS - 1)] += 1;
        }
        let mut chi2 = 0.0;
        for (i, count) in bins.iter().enumerate() {
            let expected: f64 = (0..200)
                .map(|j| {
                    let cos = -1.0 + 2.0 * (i as f64 + (f64::from(j) + 0.5) / 200.0) / BINS as f64;
                    klein_nishina_at(energy, cos)
                })
                .sum::<f64>()
                / 200.0
                * 4.0
                * std::f64::consts::PI
                / BINS as f64
                / klein_nishina(energy)
                * COUNT as f64;
            chi2 += (f64::from(*count) - expected) * (f64::from(*count) - expected) / expected;
        }
        println!("{energy} MeV: chi² {chi2:.1} for 19 degrees of freedom");
        assert!(chi2 < 43.8);
    }
    println!(
        "Compton edge of 662 keV: {:.1} keV",
        1e3 * compton_edge(0.6617)
    );
    assert!((compton_edge(0.6617) - 0.4773).abs() < 1e-4);
}

/// What one body kept, for each history.
#[derive(Default)]
struct Nothing;

impl Watcher for Nothing {
    fn step(&mut self, _step: &Step) {}
}

fn kept(space: &Space, start: Particle, count: u64, seed: u64) -> Vec<Ledger> {
    histories(
        space,
        Cuts::default(),
        |_, _| vec![start],
        |_| Nothing,
        count,
        1,
        seed,
    )
    .expect("cuts are fine")
    .into_iter()
    .map(|(_, ledger)| ledger)
    .collect()
}

/// A positron at rest becomes two photons with the energy of an electron each.
#[test]
fn positrons_end_as_two_photons() {
    let space = endless(Matter::water());
    let mut steps: Vec<Step> = vec![];
    Flight::run(
        &space,
        Cuts::default(),
        &[particle(Kind::Positron, 0.3)],
        [1, 2],
        &mut steps,
    )
    .unwrap();
    let mut photons: Vec<&Step> = vec![];
    for step in steps.iter().filter(|step| step.kind == Kind::Photon) {
        if photons.iter().all(|first| first.track != step.track) && step.energy[0] > 0.4 {
            photons.push(step);
        }
    }
    let whole: f64 = photons[..2].iter().map(|step| step.energy[0]).sum();
    assert!((whole - 2.0 * ELECTRON).abs() < 0.3 + 1e-9, "{whole}");
    assert_eq!(photons[0].from, photons[1].from);
}

/// How many of the photons that leave something in a crystal leave everything, for one of 3 by 3 inches
/// with 1 mm of aluminium around it, 10 cm from a source. Measurements are those of Heath (1964), as
/// listed by a study of 2026 in Sensors 26, 3913, whose own calculation is up to 6% off.
#[test]
fn a_crystal_keeps_as_much_as_was_measured() {
    let half = 1.5 * 0.0254;
    let shell = half + 1e-3;
    let space = Space::new(
        vec![
            Matter::new("almost nothing", 1e-12, &[(1, 1.0)], 0.0).unwrap(),
            Matter::aluminium(),
            Matter::sodium_iodide(),
        ],
        vec![
            Body::block(0, [1.0; 3]),
            Body::tube(1, shell, shell).pointed(X).at([half, 0.0, 0.0]),
            Body::tube(2, half, half).pointed(X).at([half, 0.0, 0.0]),
        ],
    )
    .unwrap();
    const COUNT: u64 = 30_000;
    let mut offs = vec![];
    for (energy, measured) in [
        (0.320, 0.820),
        (0.478, 0.668),
        (0.662, 0.536),
        (0.835, 0.474),
        (1.115, 0.395),
    ] {
        let found = histories(
            &space,
            Cuts::default(),
            |_, dice| {
                // Those directions that can hit the crystal.
                let least = 0.1 / (0.01 + shell * shell).sqrt();
                let cos = least + (1.0 - least) * dice.roll();
                vec![Particle {
                    at: [-0.1, 0.0, 0.0],
                    along: dice.turned(X, cos, false),
                    ..particle(Kind::Photon, energy)
                }]
            },
            |_| Nothing,
            COUNT,
            1,
            8,
        )
        .unwrap();
        let kept = found.iter().map(|(_, ledger)| ledger.kept[2]);
        let any = kept.clone().filter(|kept| *kept > 0.005).count() as f64;
        let all = kept.filter(|kept| *kept > energy - 0.005).count() as f64;
        let off = all / any / measured - 1.0;
        println!(
            "{energy} MeV: {:.3} of them, {measured} measured, {:+.1}%",
            all / any,
            100.0 * off
        );
        offs.push(off);
    }
    assert!(offs.iter().all(|off| off.abs() < 0.07));
    assert!(mean(&offs).abs() < 0.04);
}

/// Where the energy of a shower stays: by depth, and by the distance from its axis.
#[derive(Default)]
struct Profile {
    /// For each centimetre.
    deep: Vec<f64>,
    /// For each millimetre.
    wide: Vec<f64>,
}

impl Watcher for Profile {
    fn step(&mut self, step: &Step) {
        self.deep.resize(1000, 0.0);
        self.wide.resize(1000, 0.0);
        let [x, y, z] = [0, 1, 2].map(|i| 0.5 * (step.from[i] + step.to[i]));
        if x >= 0.0 {
            self.deep[((400.0 * x) as usize).min(999)] += step.kept;
        }
        self.wide[((1000.0 * (y * y + z * z).sqrt()) as usize).min(999)] += step.kept;
    }
}

/// Depth against the formula of Longo and Sestili as the Particle Data Group has it, and width against
/// the radius of Moliere. The rule says that 90% stay within it and 99% within 3.5 of them. Real showers
/// are a bit wider in iron and water, where finer steps change nothing.
#[test]
fn showers_are_as_deep_and_wide_as_they_should_be() {
    let cuts = Cuts {
        charged: 0.2,
        photon: 0.05,
        hit: 1.0,
        light: 0.1,
        loss: 0.15,
        ..Default::default()
    };
    for (matter, energy, count) in [
        (Matter::iron(), 20_000.0, 12),
        (Matter::lead(), 3000.0, 40),
        (Matter::water(), 5000.0, 60),
    ] {
        let unit = matter.shower_length();
        let critical = matter.critical_energy();
        let radius = 21.2052 * unit / critical;
        let name = matter.name.clone();
        let space = endless(matter);
        let kinds: &[(Kind, f64)] = if name == "lead" {
            &[(Kind::Electron, -0.5), (Kind::Photon, 0.5)]
        } else {
            &[(Kind::Electron, -0.5)]
        };
        for &(kind, more) in kinds {
            let (mut deep, mut wide) = (vec![0.0; 1000], vec![0.0; 1000]);
            for (own, _) in histories(
                &space,
                cuts,
                |_, _| vec![particle(kind, energy)],
                |_| Profile::default(),
                count,
                1,
                9,
            )
            .unwrap()
            {
                for i in 0..1000 {
                    deep[i] += own.deep[i];
                    wide[i] += own.wide[i];
                }
            }
            // The top of a parabola through the upper quarter.
            let at = |i: usize| (i as f64 + 0.5) / 400.0 / unit;
            let slab = (0.5 * unit * 400.0).max(1.0) as usize;
            let smooth: Vec<f64> = (0..999 - slab)
                .map(|i| deep[i..i + slab].iter().sum())
                .collect();
            let most = smooth.iter().copied().fold(0.0, f64::max);
            let top: Vec<f64> = (0..smooth.len())
                .filter(|i| smooth[*i] > 0.85 * most)
                .map(|i| at(i) + 0.5 * (slab as f64 - 1.0) / 400.0 / unit)
                .collect();
            let deepest = 0.5 * (top[0] + top[top.len() - 1]);
            let expected = libm::log(energy / critical) + more;
            let whole: f64 = wide.iter().sum();
            let within = |radius: f64| {
                let end = (1000.0 * radius) as usize;
                wide[..end.min(1000)].iter().sum::<f64>() / whole
            };
            let (inside, nearly) = (within(radius), within(3.5 * radius));
            println!(
                "{kind:?} with {energy} MeV in {name}: most at {deepest:.2} radiation lengths, \
                 the formula says {expected:.2}. {:.1}% within the radius of Moliere, {:.1} mm, and {:.1}% within 3.5",
                100.0 * inside,
                1000.0 * radius,
                100.0 * nearly
            );
            assert!((deepest - expected).abs() < 0.75);
            assert!((0.82..0.91).contains(&inside) && nearly > 0.97);
        }
    }
}

/// The same seed gives the same, on any number of processors, and another seed something else.
#[test]
fn histories_repeat() {
    let space = Space::new(vec![Matter::lead()], vec![Body::ball(0, 0.02)]).unwrap();
    let start = particle(Kind::Photon, 30.0);
    let first = kept(&space, start, 40, 11);
    assert_eq!(first, kept(&space, start, 40, 11));
    assert_ne!(first, kept(&space, start, 40, 12));
    // One after the other gives the same as all at once.
    for (i, ledger) in first.iter().enumerate() {
        let own = Flight::run(
            &space,
            Cuts::default(),
            &[start],
            [11, 2 * i as u64],
            &mut (),
        )
        .unwrap();
        assert_eq!(own, *ledger);
    }
}

/// A magnetic field bends a fast particle into a circle.
#[test]
fn fields_bend_as_they_should() {
    let nothing = Matter::new("almost nothing", 1e-12, &[(1, 1.0)], 0.0).unwrap();
    let space = endless(nothing).with_field([0.0, 0.0, 2.0]);
    let cuts = Cuts {
        longest: 0.01,
        ..Default::default()
    };
    for (kind, side) in [(Kind::Electron, 1.0), (Kind::Positron, -1.0)] {
        // Its momentum, and the radius in metres: p / (0.3 B).
        let energy = 100.0;
        let momentum = f64::sqrt(energy * (energy + 2.0 * ELECTRON));
        let radius = momentum / (299.792_458 * 2.0);
        let mut steps: Vec<Step> = vec![];
        let start = Particle {
            energy,
            ..particle(kind, energy)
        };
        let short = Space::new(space.matters.clone(), vec![Body::ball(0, 1.9 * radius)])
            .unwrap()
            .with_field(space.field);
        Flight::run(&short, cuts, &[start], [1, 1], &mut steps).unwrap();
        for step in &steps {
            let [x, y, _] = step.to;
            let off =
                ((x * x + (y - side * radius) * (y - side * radius)).sqrt() / radius - 1.0).abs();
            assert!(off < 2e-3, "{kind:?} at {x}, {y}: {off}");
        }
        assert!(steps.len() > 30);
    }
}
