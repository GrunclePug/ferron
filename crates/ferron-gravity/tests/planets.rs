//! The real Solar System: start from where it was in 2000, and compare with NASA's own numbers
//! for 2010 and 2100.

use ferron_gravity::{Body, D3, Dim, Orbits};

/// The speed of light in km/s.
const LIGHT: f64 = 299_792.458;
const DAY: f64 = 86_400.0;

struct Known {
    name: &'static str,
    pull: f64,
    /// Days since the start, with the place and velocity.
    rows: Vec<(f64, Body<D3>)>,
}

fn known() -> Vec<Known> {
    let mut all: Vec<Known> = Vec::new();
    for line in include_str!("../src/planets.txt").lines() {
        if line.starts_with('#') {
            continue;
        }
        let number = |text: &str| text.parse::<f64>().expect("a number");
        if let Some(row) = line.strip_prefix(' ') {
            let row: Vec<f64> = row.split_whitespace().map(number).collect();
            let known = all.last_mut().expect("a name comes first");
            let body = Body {
                mass: known.pull,
                place: D3::dvec(|axis| row[1 + axis]),
                velocity: D3::dvec(|axis| row[4 + axis]),
            };
            known.rows.push((row[0], body));
        } else {
            let (name, pull) = line.split_once(' ').expect("a name and a number");
            all.push(Known {
                name,
                pull: number(pull),
                rows: Vec::new(),
            });
        }
    }
    all
}

/// How far each body is from where NASA has it, in km, seen from the body next to it.
fn off(orbits: &Orbits<D3>, known: &[Known], row: usize) -> Vec<f64> {
    let bodies = orbits.bodies();
    (1..known.len())
        .map(|i| {
            // The Moon as seen from the Earth, and all others from the Sun.
            let from = if known[i].name == "Moon" { i - 1 } else { 0 };
            let ours = bodies[i].place - bodies[from].place;
            let theirs = known[i].rows[row].1.place - known[from].rows[row].1.place;
            (ours - theirs).length()
        })
        .collect()
}

#[test]
fn a_century_of_planets() {
    let known = known();
    let start: Vec<Body<D3>> = known.iter().map(|known| known.rows[0].1).collect();
    let newton = Orbits::new(1.0, &start);
    let einstein = newton.clone().with_relativity(LIGHT);
    let follow = |mut orbits: Orbits<D3>| {
        let energy = orbits.energy();
        let off = [1, 2].map(|row| {
            let time = known[0].rows[row].0 * DAY;
            orbits.advance_to(time).expect("no collision");
            off(&orbits, &known, row)
        });
        let lost = (orbits.energy() / energy - 1.0).abs();
        assert!(lost < 1e-14, "{lost:e}");
        off
    };
    let (newton, einstein) = std::thread::scope(|scope| {
        let newton = scope.spawn(|| follow(newton));
        let einstein = follow(einstein);
        (newton.join(), einstein)
    });
    let newton = newton.expect("the other thread is fine");

    // In km, after 10 and after 100 years. What is left comes from what isn't here: asteroids,
    // and that the Earth is flat at its poles and has tides, which matters to the Moon.
    let limits = [
        ("Mercury", 2.0, 20.0),
        ("Venus", 1.0, 2.0),
        ("Earth", 5.0, 50.0),
        ("Moon", 250.0, 2500.0),
        ("Mars", 2.0, 50.0),
        ("Jupiter", 2.0, 50.0),
        ("Saturn", 10.0, 50.0),
        ("Uranus", 10.0, 250.0),
        ("Neptune", 10.0, 1500.0),
        ("Pluto", 10.0, 1500.0),
    ];
    println!("km off after 10 and 100 years, with Newton's gravity and with relativity");
    for (i, (name, soon, late)) in limits.into_iter().enumerate() {
        assert_eq!(name, known[i + 1].name);
        let now = [newton[0][i], newton[1][i], einstein[0][i], einstein[1][i]];
        println!(
            "{name:8} {:8.1} {:8.1} {:8.1} {:8.1}",
            now[0], now[1], now[2], now[3]
        );
        assert!(now[2] < soon && now[3] < late, "{name}");
    }
    assert!(newton[1][0] > 7000.0, "Mercury needs relativity");
}
