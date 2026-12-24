//! How exact orbits are and how long they take, next to the simple leapfrog method. `make
//! gravity-bench` runs it.

use std::f64::consts::TAU;
use std::time::Instant;

use ferron_gravity::{Body, D2, D3, Dim, Elements, Orbits};

/// Follow bodies with a fixed step, moving and accelerating them in turn. It is the usual way to
/// follow planets, and its energy error doesn't grow with time.
fn leapfrog<D: Dim>(bodies: &mut [Body<D>], time: f64, steps: u32) {
    let step = time / f64::from(steps);
    let drift = |bodies: &mut [Body<D>], time: f64| {
        for body in bodies {
            body.place += body.velocity * time;
        }
    };
    drift(bodies, 0.5 * step);
    for i in 1..=steps {
        for i in 1..bodies.len() {
            for j in 0..i {
                let away = bodies[j].place - bodies[i].place;
                let squared = D::dot(away, away);
                let near = step / (squared * squared.sqrt());
                let (pull_i, pull_j) = (bodies[i].mass * near, bodies[j].mass * near);
                bodies[i].velocity += away * pull_j;
                bodies[j].velocity -= away * pull_i;
            }
        }
        drift(bodies, if i == steps { 0.5 * step } else { step });
    }
}

#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn milliseconds(work: impl FnOnce()) -> f64 {
    let start = Instant::now();
    work();
    start.elapsed().as_secs_f64() * 1000.0
}

fn length<D: Dim>(v: D::DVec) -> f64 {
    D::dot(v, v).sqrt()
}

/// The Sun and the planets with the Moon, in km and s, with the constant of gravity as part of
/// the masses.
fn planets() -> Vec<Body<D3>> {
    let mut all: Vec<Body<D3>> = Vec::new();
    let mut first = false;
    for line in include_str!("../tests/planets.txt").lines() {
        let number = |text: &str| text.parse::<f64>().expect("a number");
        if line.starts_with('#') {
            continue;
        } else if !line.starts_with(' ') {
            let (_, pull) = line.split_once(' ').expect("a name and a number");
            all.push(Body {
                mass: number(pull),
                ..Body::default()
            });
            first = true;
        } else if first {
            let row: Vec<f64> = line.split_whitespace().map(number).collect();
            let body = all.last_mut().expect("a name comes first");
            body.place = D3::dvec(|axis| row[1 + axis]);
            body.velocity = D3::dvec(|axis| row[4 + axis]);
            first = false;
        }
    }
    all
}

fn century() {
    println!("The Sun, the planets and the Moon for 100 years:");
    println!("  method                  time      Mercury off by");
    let start = planets();
    let time = 36_525.0 * 86_400.0;
    let mut orbits = Orbits::new(1.0, &start);
    let taken = milliseconds(|| orbits.advance_to(time).expect("no collision"));
    let exact = orbits.bodies();
    let mercury = |bodies: &[Body<D3>]| bodies[1].place - bodies[0].place;
    // Going back again shows how far off it can be.
    orbits.advance_to(0.0).expect("no collision");
    let off = length::<D3>(mercury(&orbits.bodies()) - mercury(&start));
    println!("  Orbits            {taken:8.0} ms  {off:14.6} km (there and back)");
    for hours in [24.0, 6.0, 1.0, 0.25] {
        let mut bodies = start.clone();
        let steps = libm::round(time / (hours * 3600.0)) as u32;
        let taken = milliseconds(|| leapfrog(&mut bodies, time, steps));
        let off = length::<D3>(mercury(&bodies) - mercury(&exact));
        println!("  leapfrog, {hours:5} h {taken:8.0} ms  {off:14.0} km");
    }
}

fn comet() {
    println!("\nA comet with an eccentricity of 0.99 for 100 turns:");
    println!("  method                     time      off by, in half long axes");
    let shape = Elements {
        semi_major: 1.0,
        eccentricity: 0.99,
        mean_anomaly: 2.0,
        ..Elements::default()
    };
    let sun = Body::<D2> {
        mass: 1.0,
        ..Body::default()
    };
    let start = [sun, shape.body(1.0)];
    let time = 100.0 * TAU;
    let off = |bodies: &[Body<D2>]| length::<D2>(bodies[1].place - start[1].place);
    let mut orbits = Orbits::new(1.0, &start);
    let taken = milliseconds(|| orbits.advance_to(time).expect("no collision"));
    println!(
        "  Orbits               {taken:8.1} ms  {:10.1e}",
        off(&orbits.bodies())
    );
    for per_turn in [10_000_u32, 100_000, 1_000_000] {
        let mut bodies = start;
        let taken = milliseconds(|| leapfrog(&mut bodies, time, 100 * per_turn));
        println!(
            "  leapfrog, {per_turn:7} a turn {taken:5.0} ms  {:10.1e}",
            off(&bodies)
        );
    }
}

fn long_run() {
    println!("\nThe Sun, Jupiter and Saturn for a long time:");
    println!("  turns of Jupiter  relative error of the energy  steps a second");
    let all = planets();
    let mut orbits = Orbits::new(1.0, &[all[0], all[6], all[7]]);
    let energy = orbits.energy();
    let mut turns = 0;
    let turn = 4332.59 * 86_400.0;
    for power in 1..=5 {
        let mut largest = 0.0_f64;
        let mut steps = 0_u32;
        let until = 10_i32.pow(power);
        let taken = milliseconds(|| {
            while turns < until {
                turns += 1;
                while orbits.time() < f64::from(turns) * turn {
                    orbits.step().expect("no collision");
                    steps += 1;
                }
                largest = largest.max((orbits.energy() / energy - 1.0).abs());
            }
        });
        let speed = f64::from(steps) / taken * 1000.0;
        println!("  {until:16}  {largest:28.1e}  {speed:14.0}");
    }
}

fn main() {
    century();
    comet();
    long_run();
}
