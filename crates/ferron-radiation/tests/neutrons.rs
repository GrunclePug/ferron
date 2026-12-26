//! Neutrons in water against theory and measurements.

use ferron_radiation::{
    Body, Crowd, Dice, Follower, Hop, Matter, Met, NEUTRON, Neutron, Neutrons, RadiationError,
    Space, Vec3, as_warm_as_water,
};

/// Boltzmann's constant times 293.6 K \[MeV\].
const WARMTH: f64 = 8.617_333e-11 * 293.6;

/// Water at 20 °C, with boric acid for some share of boron.
fn water(boron: f64) -> Matter {
    let (h, o) = (2.0 * 1.007_97, 15.999);
    let mut parts = vec![(1, h / (h + o)), (8, o / (h + o))];
    if boron > 0.0 {
        parts.push((5, boron));
    }
    Matter::new("water", 0.9982, &parts, 79.7).expect("it is fine")
}

/// Water without an end.
fn sea(boron: f64, flat: bool) -> Neutrons {
    let space = Space::new(vec![water(boron)], vec![Body::ball(0, 1e4)]).expect("it is fine");
    Neutrons::new(&if flat { space.flat() } else { space }).expect("it is fine")
}

fn square(v: Vec3) -> f64 {
    v.iter().map(|v| v * v).sum()
}

fn from_the_middle(energy: f64, flat: bool, dice: &mut Dice) -> Neutron {
    Neutron {
        at: [0.0; 3],
        along: dice.direction(flat),
        energy,
        time: 0.0,
    }
}

/// The energy of a neutron that is as warm as water.
fn warm(dice: &mut Dice) -> f64 {
    let cos = libm::cos(std::f64::consts::FRAC_PI_2 * dice.roll());
    WARMTH * (dice.far() + dice.far() * cos * cos)
}

/// A mean, and how far off it may be.
#[derive(Clone, Copy, Debug, Default)]
struct Mean([f64; 3]);

impl Mean {
    fn add(&mut self, value: f64, weight: f64) {
        self.0[0] += weight;
        self.0[1] += weight * value;
        self.0[2] += weight * value * value;
    }

    fn join(all: impl IntoIterator<Item = Self>) -> Self {
        all.into_iter().fold(Self::default(), |a, b| {
            Self(std::array::from_fn(|i| a.0[i] + b.0[i]))
        })
    }

    fn get(&self) -> f64 {
        self.0[1] / self.0[0]
    }

    /// If each of some number of values is on its own.
    fn off(&self, count: f64) -> f64 {
        let mean = self.get();
        ((self.0[2] / self.0[0] - mean * mean) / count).sqrt()
    }
}

/// The logarithm of the energy that hits on hydrogen and on oxygen leave, on average.
#[derive(Default)]
struct Losses([Mean; 2]);

impl Follower for Losses {
    fn hop(&mut self, hop: &Hop) {
        let which = match hop.met {
            Met::Bounce(1) => 0,
            Met::Bounce(8) => 1,
            _ => return,
        };
        if (1e-4..1e-2).contains(&hop.energy[0]) {
            self.0[which].add(libm::log(hop.energy[0] / hop.energy[1]), 1.0);
        }
    }
}

#[test]
fn hits_take_as_much_energy_as_billiard_balls() {
    let sea = sea(0.0, false);
    let seen = sea.many(
        |_, dice| from_the_middle(1e-2, false, dice),
        |_| Losses::default(),
        60_000,
        1000,
        1,
    );
    for (which, ratio) in [(0, 0.999_167), (1, 15.857_5)] {
        let mean = Mean::join(seen.iter().map(|l| l.0[which]));
        let a: f64 = ((ratio - 1.0) / (ratio + 1.0)) * ((ratio - 1.0) / (ratio + 1.0));
        let right = 1.0 + a * libm::log(a) / (1.0 - a);
        let off = mean.off(mean.0[0]);
        println!("{ratio}: {:.5} ± {off:.5} (theory {right:.5})", mean.get());
        assert!((mean.get() - right).abs() < 4.0 * off);
        assert!((mean.get() / right - 1.0).abs() < 0.01);
    }
}

/// When and where neutrons are caught, by what, and what their energies are after some time.
#[derive(Default)]
struct Ends {
    time: Mean,
    square: Mean,
    by_boron: f64,
    /// Time spent at energies, in steps of a tenth of the warmth.
    energies: Vec<f64>,
    energy: Mean,
}

impl Follower for Ends {
    fn hop(&mut self, hop: &Hop) {
        const LATER: f64 = 30_000.0;
        if hop.time[1] > LATER {
            let time = hop.time[1] - hop.time[0].max(LATER);
            self.energy.add(hop.energy[0], time);
            self.energies.resize(120, 0.0);
            let place = (10.0 * hop.energy[0] / WARMTH) as usize;
            if let Some(own) = self.energies.get_mut(place) {
                *own += time;
            }
        }
        if hop.met.ends() {
            self.time.add(hop.time[1], 1.0);
            self.square.add(square(hop.to), 1.0);
            self.by_boron += f64::from(u8::from(hop.met == Met::Broken(5)));
        }
    }
}

/// Slow neutrons become as warm as water, live as long as the chance to be caught says, and get as far
/// as DeJuren and Rosenwasser (1953) measured: 2.763 ± 0.015 cm.
#[test]
fn warm_neutrons_live_and_wander_as_measured() {
    const COUNT: u64 = 150_000;
    for (flat, boron) in [(false, 0.0), (true, 0.0), (false, 1e-3)] {
        let sea = sea(boron, flat);
        let seen = sea.many(
            |_, dice| {
                let energy = warm(dice);
                from_the_middle(energy, flat, dice)
            },
            |_| Ends::default(),
            COUNT,
            500,
            2,
        );
        let count = COUNT as f64;
        let time = Mean::join(seen.iter().map(|e| e.time));
        let right = 1.0 / (sea.lost(0, WARMTH) * Neutron::speed(WARMTH));
        println!(
            "flat {flat}, boron {boron}: {:.2} ± {:.2} µs (by the chance {:.2})",
            time.get() * 1e-3,
            time.off(count) * 1e-3,
            right * 1e-3
        );
        assert!((time.get() - right).abs() < 4.0 * time.off(count));
        let far = Mean::join(seen.iter().map(|e| e.square));
        // The square of the way is the same in 2D, where it has two parts instead of three.
        let length = 100.0 * (far.get() / 6.0).sqrt();
        let off = 0.5 * length * far.off(count) / far.get();
        println!(
            "diffusion length {length:.3} ± {off:.3} cm (measured 2.763 ± 0.015 without boron)"
        );
        if boron == 0.0 {
            assert!((length / 2.763 - 1.0).abs() < 0.02);
        }
        let energy = Mean::join(seen.iter().map(|e| e.energy)).get() / WARMTH;
        println!("mean energy {energy:.4} of the warmth (1.5)");
        assert!((energy / 1.5 - 1.0).abs() < 0.006);
        let whole: f64 = seen.iter().flat_map(|e| &e.energies).sum();
        let mut worst = [0.0_f64; 2];
        for low in (0..60).step_by(5) {
            let part = |e: &Ends| e.energies.iter().skip(low).take(5).sum::<f64>();
            let found = seen.iter().map(part).sum::<f64>() / whole;
            let right: f64 = (0..500)
                .map(|i| {
                    let x = (low as f64 + (f64::from(i) + 0.5) / 100.0) / 10.0 * WARMTH;
                    as_warm_as_water(x) * WARMTH / 1000.0
                })
                .sum();
            let worst = &mut worst[usize::from(low >= 35)];
            *worst = worst.max((found / right - 1.0).abs());
        }
        println!(
            "off from Maxwell by at most {:.2}% up to 3.5 warmths, {:.2}% up to 6",
            100.0 * worst[0],
            100.0 * worst[1]
        );
        assert!(worst[0] < 0.015 && worst[1] < 0.05);
        if boron > 0.0 {
            println!(
                "{} of {count} caught by boron",
                seen.iter().map(|e| e.by_boron).sum::<f64>()
            );
        }
    }
}

/// The mean square of how far neutrons are from the start while they have about some energy.
struct Age(Mean, f64);

impl Follower for Age {
    fn hop(&mut self, hop: &Hop) {
        if (hop.energy[0] / self.1 - 1.0).abs() < 0.1 {
            // The mean on a straight piece.
            let middle = std::array::from_fn(|i| 0.5 * (hop.from[i] + hop.to[i]));
            let long = square(std::array::from_fn(|i| hop.to[i] - hop.from[i]));
            self.0.add(square(middle) + long / 12.0, long.sqrt());
        }
    }
}

/// A sixth of the mean square distance at which neutrons of fission pass 1.46 eV: 27.3 ± 0.9 cm² in the
/// measurement of Lombard and Blanchard (1960). A separate program with the full tables, in which nuclei stand
/// still, gives 25.9.
#[test]
fn fast_neutrons_slow_down_as_far_as_measured() {
    const COUNT: u64 = 1_000_000;
    let mut found = vec![];
    for flat in [false, true] {
        let seen = sea(0.0, flat).many(
            |_, dice| {
                let energy = Neutron::fission(dice);
                from_the_middle(energy, flat, dice)
            },
            |_| Age(Mean::default(), 1.46e-6),
            COUNT,
            2000,
            3,
        );
        let age = |part: &[Age]| 1e4 * Mean::join(part.iter().map(|a| a.0)).get() / 6.0;
        // A few get very far, so the error is that of groups.
        let mut groups = Mean::default();
        seen.chunks(25).for_each(|part| groups.add(age(part), 1.0));
        let (age, off) = (age(&seen), groups.off(groups.0[0] - 1.0));
        println!("flat {flat}: age {age:.2} ± {off:.2} cm² (measured 27.3 ± 0.9)");
        assert!((age - 27.3).abs() < 2.0 && (age - 25.93).abs() < 3.0 * off);
        assert!(off < 0.3);
        found.push(age);
    }
    assert!((found[0] / found[1] - 1.0).abs() < 0.04);
}

#[test]
fn fission_neutrons_have_two_mev() {
    const COUNT: u32 = 2_000_000;
    // Up to 10 MeV, where the tables end.
    let shape = |e: f64| libm::exp(-e / 0.965) * libm::sinh((2.29 * e).sqrt());
    let places = (0..10_000).map(|i| (f64::from(i) + 0.5) * 1e-3);
    let whole: f64 = places.clone().map(shape).sum();
    let right = places.map(|e| e * shape(e)).sum::<f64>() / whole;
    let mut dice = Dice::new(5, 5);
    let mut mean = Mean::default();
    for _ in 0..COUNT {
        mean.add(Neutron::fission(&mut dice), 1.0);
    }
    let off = mean.off(f64::from(COUNT));
    println!("{:.4} ± {off:.4} MeV ({right:.4})", mean.get());
    assert!((mean.get() - right).abs() < 4.0 * off);
    let slow = Neutron::speed(0.0253e-6);
    println!("{:.1} m/s at 0.0253 eV (2200)", slow * 1e9);
    assert!((slow * 1e9 - 2200.0).abs() < 1.0);
    assert!(Neutron::speed(NEUTRON) / 0.299_792_458 > 0.86);
}

/// Pieces of a way join, every neutron ends once, and the same seed gives the same ways.
#[test]
fn nothing_is_lost_and_seeds_repeat() {
    let space = Space::new(
        vec![water(0.0), water(0.02)],
        vec![
            Body::ball(0, 0.15),
            Body::block(1, [0.02, 0.05, 0.05]).at([0.07, 0.0, 0.0]),
        ],
    )
    .expect("it is fine");
    for space in [space.clone(), space.flat()] {
        let flat = space.flat;
        let neutrons = Neutrons::new(&space).expect("it is fine").until(2e5);
        let run = |together| {
            let parts = neutrons.many(
                |_, dice| {
                    let energy = Neutron::fission(dice);
                    from_the_middle(energy, flat, dice)
                },
                |_| vec![],
                2000,
                together,
                9,
            );
            parts.concat()
        };
        let hops: Vec<Hop> = run(100);
        assert_eq!(hops, run(7));
        let mut ends = [0; 5];
        let mut last: Option<Hop> = None;
        for hop in &hops {
            if let Some(last) = last.filter(|last| !last.met.ends()) {
                let gap = std::array::from_fn(|i| hop.from[i] - last.to[i]);
                assert!(square(gap) < 1e-20);
                assert_eq!((hop.time[0], hop.energy[0]), (last.time[1], last.energy[1]));
            } else {
                assert_eq!(hop.from, [0.0; 3]);
            }
            assert!(hop.time[1] >= hop.time[0] && hop.energy[1] >= 0.0);
            assert!(!flat || hop.to[2] == 0.0);
            assert_eq!(space.body_at(hop.from), Some(hop.body as usize));
            let which = match hop.met {
                Met::Caught(_) => 0,
                Met::Broken(5) => 1,
                Met::Broken(_) => 2,
                Met::Left => 3,
                Met::Late => 4,
                _ => {
                    last = Some(*hop);
                    continue;
                }
            };
            ends[which] += 1;
            last = Some(*hop);
        }
        println!("flat {flat}: caught, by boron, other, left, late: {ends:?}");
        assert_eq!(ends.iter().sum::<i32>(), 2000);
        assert!(ends[1] > 50 && ends[0] > 500 && ends[3] > 100);
    }
    let lead = Space::new(vec![Matter::lead()], vec![Body::ball(0, 1.0)]).expect("it is fine");
    assert!(matches!(
        Neutrons::new(&lead),
        Err(RadiationError::Space(_))
    ));
}

/// Which neutron did each hop.
#[derive(Default)]
struct Named(u64, Vec<(u64, Hop)>);

impl Follower for Named {
    fn hop(&mut self, hop: &Hop) {
        self.1.push((self.0, *hop));
    }

    fn turn_to(&mut self, number: u64) {
        self.0 = number;
    }
}

/// Neutrons that share a clock go the same ways as those that are followed one after the other.
#[test]
fn a_crowd_does_the_same_in_any_pieces_of_time() {
    const COUNT: u64 = 1500;
    let sea = sea(1e-3, false);
    let source = |_: u64, dice: &mut Dice| {
        let energy = Neutron::fission(dice);
        from_the_middle(energy, false, dice)
    };
    let alone = sea.many(source, |_| Named::default(), COUNT, 100, 4);
    let alone: Vec<(u64, Hop)> = alone.into_iter().flat_map(|own| own.1).collect();
    for factor in [1.5, 20.0] {
        let mut crowd = Crowd::new(&sea, source, COUNT, 4);
        let (mut time, mut heard) = (1.0, vec![]);
        while !crowd.ones.is_empty() {
            for one in &crowd.ones {
                assert!(one.hop.time[1] > crowd.time && one.hop.time[0] <= crowd.time);
            }
            time *= factor;
            let some = crowd.pass(&sea, time, Named::default);
            heard.extend(some.into_iter().flat_map(|own| own.1));
        }
        heard.sort_by_key(|(number, _)| *number);
        assert_eq!(heard, alone);
    }
    println!("{} hops of {COUNT} neutrons are the same", alone.len());
}
