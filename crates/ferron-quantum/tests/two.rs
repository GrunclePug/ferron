//! Two particles on a line against formulas.

use ferron_core::Rng;
use ferron_quantum::{
    Complex, PlainWave, Splitting, WaveSettings, each_alone, keep_first_near, known, look_at_first,
    schmidt_number,
};

/// A packet for one of them.
fn packet(at: f64, wide: f64, speed: f64, place: f64) -> Complex {
    let off = (place - at) / wide;
    Complex::turned(libm::exp(-0.25 * off * off), speed * place)
}

/// Two packets that fly at each other, with a soft hill between both.
struct Meeting {
    speed: f64,
    wide: f64,
    far: f64,
    height: f64,
    width: f64,
}

impl Meeting {
    fn settings() -> WaveSettings {
        let mut settings = WaveSettings::new([128, 128, 1], 0.375);
        settings.splitting = Splitting::Chin;
        settings.time_step = 0.02;
        settings
    }

    fn wave(&self) -> PlainWave {
        let settings = Self::settings();
        let start = settings.sample(|[x, y, _]| {
            packet(-self.far, self.wide, self.speed, x)
                * packet(self.far, self.wide, -self.speed, y)
        });
        let push = settings.sample(|[x, y, _]| {
            let cosh = libm::cosh((x - y) / self.width);
            self.height / (cosh * cosh)
        });
        PlainWave::new(settings, start, push).expect("it makes sense")
    }

    /// The chance that they have changed sides, and how many states each one is in. `more` is energy
    /// that they have besides that of their speeds.
    fn after(&self, meetings: u32, more: f64) -> [f64; 2] {
        // Both together are like one particle with half the mass, at a hill that stands still.
        let passes =
            |speed| known::through_hill(speed * speed + more, self.height, self.width, 0.5);
        known::after_meetings(passes, self.speed, self.wide, meetings)
    }
}

/// The chance that the first one is to the right of the second.
fn passed(wave: &PlainWave) -> f64 {
    let settings = wave.settings();
    let cells = wave.field().iter().enumerate();
    let parts = cells.map(|(cell, value)| {
        let [x, y, _] = settings.place(cell);
        // The line itself belongs to both sides.
        let share = match x.total_cmp(&y) {
            std::cmp::Ordering::Less => 0.0,
            std::cmp::Ordering::Equal => 0.5,
            std::cmp::Ordering::Greater => 1.0,
        };
        value.power() * share
    });
    parts.sum::<f64>() * settings.volume()
}

#[test]
fn the_number_of_states_is_right() {
    let n = 60;
    let place = |i: usize| 0.2 * (i as f64 - 29.5);
    let both = |wave: &dyn Fn(f64, f64) -> Complex| -> Vec<Complex> {
        (0..n * n)
            .map(|i| wave(place(i % n), place(i / n)))
            .collect()
    };
    let alone = both(&|x, y| packet(-1.0, 0.8, 2.0, x) * packet(1.5, 0.5, -1.0, y));
    let two = both(&|x, y| {
        packet(-3.0, 0.4, 0.0, x) * packet(3.0, 0.4, 1.0, y)
            + packet(3.0, 0.4, 2.0, x) * packet(-3.0, 0.4, 0.0, y)
    });
    // Together both are 3 times as spread out as apart.
    let bell = both(&|x, y| {
        let [sum, apart] = [x + y, x - y];
        libm::exp(-sum * sum / (8.0 * 1.44) - apart * apart / (8.0 * 0.16)).into()
    });
    for (name, field, formula) in [
        ("each alone", alone, 1.0),
        ("one of two", two, 2.0),
        ("bell curve", bell, 0.5 * (3.0 + 1.0 / 3.0)),
    ] {
        let number = schmidt_number(&field, n);
        println!("{name}: {number:.9}, by formula {formula:.9}");
        assert!((number - formula).abs() < 1e-9 * formula);
    }
}

#[test]
fn springs_entangle_by_their_formula() {
    let mut settings = WaveSettings::new([64, 64, 1], 0.25);
    settings.splitting = Splitting::Chin;
    settings.time_step = 0.01;
    // Both are at rest in a bowl, and at the start a spring appears between them.
    let spring = 1.5;
    let start = settings.sample(|[x, y, _]| libm::exp(-0.5 * (x * x + y * y)).into());
    let potential =
        settings.sample(|[x, y, _]| 0.5 * (x * x + y * y) + 0.5 * spring * (x - y) * (x - y));
    let mut wave = PlainWave::new(settings, start, potential).expect("it makes sense");
    let fast = libm::sqrt(1.0 + 2.0 * spring);
    let mut worst: f64 = 0.0;
    let mut most: f64 = 1.0;
    for _ in 0..12 {
        wave.step(20);
        // The wave stays a bell curve: exp(-a (x + y)²/2 - b (x - y)²/2). Only b changes.
        let (sin, cos) = libm::sincos(fast * wave.time());
        let [half, a] = [0.5 * fast, 0.5];
        let b =
            Complex::new(a * cos, half * sin) * Complex::new(half * cos, a * sin).inverse() * half;
        let own = 0.5 * (a + b.re);
        let shared = (Complex::from(a) + -b) * 0.5;
        let square = shared * shared;
        let even = 2.0 * own - square.re / own;
        let mixed = shared.power() / own;
        let top = 2.0 * own - 2.0 * shared.re * shared.re / own;
        let formula = libm::sqrt(even * even - mixed * mixed) / top;
        let number = schmidt_number(wave.field(), 64);
        worst = worst.max((number - formula).abs());
        most = most.max(number);
    }
    println!("up to {most:.6} states, off by {worst:.1e}");
    assert!(most > 1.2);
    assert!(worst < 1e-9);
}

#[test]
fn two_that_meet_are_entangled_by_the_chance_to_pass() {
    for height in [0.0, 12.0, 17.0, 24.0] {
        let meeting = Meeting {
            speed: 4.0,
            wide: 2.2,
            far: 9.0,
            height,
            width: 0.5,
        };
        let mut wave = meeting.wave();
        let before = wave.totals();
        wave.step(225);
        let after = wave.totals();
        let through = passed(&wave);
        let [formula, states] = meeting.after(1, 0.0);
        let number = schmidt_number(wave.field(), 128);
        println!(
            "push of {height}: {through:.4} pass, by formula {formula:.4}; {number:.4} states, by \
             formula {states:.4}"
        );
        assert!((through - formula).abs() < 1e-3);
        assert!((number - states).abs() < 2e-3);
        // What one gives, the other takes.
        let sum = |momentum: [f64; 3]| momentum[0] + momentum[1];
        assert!((sum(before.momentum) - sum(after.momentum)).abs() < 1e-9);
        let energy = [before, after].map(|totals| totals.kinetic + totals.potential);
        assert!((energy[1] / energy[0] - 1.0).abs() < 1e-4, "{energy:?}");
    }
}

/// In a bowl they come back, and then both ways add up again.
#[test]
fn two_that_meet_again_undo_a_part_of_it() {
    // A bell curve that keeps its width, and is this fast in the middle.
    let far = 10.0;
    let steep = 0.45;
    let meeting = Meeting {
        speed: far * steep,
        wide: libm::sqrt(0.5 / steep),
        far,
        height: 21.0,
        width: 0.5,
    };
    let mut settings = Meeting::settings();
    settings.spacing = 0.25;
    settings.time_step = 0.01;
    let start = settings
        .sample(|[x, y, _]| packet(-far, meeting.wide, 0.0, x) * packet(far, meeting.wide, 0.0, y));
    let potential = settings.sample(|[x, y, _]| {
        let cosh = libm::cosh((x - y) / meeting.width);
        0.5 * steep * steep * (x * x + y * y) + meeting.height / (cosh * cosh)
    });
    let mut wave = PlainWave::new(settings, start, potential).expect("it makes sense");
    let back = (std::f64::consts::PI / steep / 0.01).round() as u32;
    for meetings in 1..=3 {
        wave.step(back);
        let [through, number] = [passed(&wave), schmidt_number(wave.field(), 128)];
        // Not all parts of a packet are in the middle at the same time, and the bowl makes those
        // faster that still have to get there.
        let [formula, states] = meeting.after(meetings, 0.25 * steep);
        println!(
            "after {meetings}: {through:.4} on the other side, by formula {formula:.4}; {number:.4} \
             states, by formula {states:.4}"
        );
        // The formula takes the speeds for a bell curve, which adds up a little more each time.
        assert!((through - formula).abs() < 7e-3);
        assert!((number - states).abs() < 0.012);
    }
}

#[test]
fn a_look_at_one_tells_about_both() {
    let meeting = Meeting {
        speed: 4.0,
        wide: 2.2,
        far: 9.0,
        height: 17.0,
        width: 0.5,
    };
    let mut wave = meeting.wave();
    wave.step(225);
    let settings = Meeting::settings();
    let [_, before] = each_alone(wave.field(), 128);
    let mean = |chances: &[f64]| -> f64 {
        let parts = chances.iter().enumerate();
        parts
            .map(|(cell, chance)| settings.along(1, cell) * chance)
            .sum()
    };
    let blur = 3.0;
    let mut rng = Rng::new(7, 0);
    let mut sides = [0; 2];
    for _ in 0..200 {
        let mut field = wave.field().to_vec();
        let seen = look_at_first(&mut field, 128, blur, &mut rng);
        let at = (seen - 64.0) * settings.spacing;
        let [_, second] = each_alone(&field, 128);
        // The other one is on the other side, and in a single packet.
        assert!(at * mean(&second) < 0.0, "{at} and {}", mean(&second));
        assert!((mean(&second).abs() - 9.0).abs() < 1.5);
        assert!(schmidt_number(&field, 128) < 1.1);
        sides[usize::from(at > 0.0)] += 1;
    }
    let share = f64::from(sides[1]) / 200.0;
    let through = passed(&wave);
    println!("seen on the right in {share}, by the wave {through:.3}");
    assert!((share - through).abs() < 4.0 * libm::sqrt(through * (1.0 - through) / 200.0));

    // The mean over everything that the look could say is what the second one had before.
    let mut sum = vec![0.0; 128];
    for i in -60..316 {
        let mut field = wave.field().to_vec();
        keep_first_near(&mut field, 128, f64::from(i) * 0.5, blur);
        let (rows, _) = field.as_chunks::<128>();
        for (sum, row) in sum.iter_mut().zip(rows) {
            *sum += 0.5 * settings.volume() * row.iter().map(|value| value.power()).sum::<f64>();
        }
    }
    let off = sum.iter().zip(&before).map(|(a, b)| (a - b).abs());
    let off = off.fold(0.0, f64::max);
    println!("the second one's chances change by {off:.1e}");
    assert!(off < 1e-14);
}
