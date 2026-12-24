//! Springs, mostly against what textbooks say about them.

use std::f64::consts::{PI, SQRT_2, TAU};

use ferron_core::Rng;
use ferron_core::glam::{Vec2, Vec3};
use ferron_particles::{
    Bond, D2, D3, Dim, GridSettings, Hinge, ParticleError, Particles, Pull, Springs, Start,
};

use crate::common::{
    State, advance, differences, drift, largest, lavapipe, length, offset, read, run, state,
};

/// Springs without anything else that moves particles or slows them down, in a box from 0 to
/// `size`.
fn plain<D: Dim>(size: D::Vec, radius: f32, time_step: f32) -> Springs<D> {
    Springs {
        grid: GridSettings {
            lower: D::vec(|_| 0.0),
            size,
            wrap: D::per_axis(|_| false),
            radius,
        },
        stiffness: 1.0,
        contact: 0.0,
        damping: 0.0,
        stretch: f32::INFINITY,
        gravity: D::vec(|_| 0.0),
        half_life: f32::INFINITY,
        pull: None,
        time_step,
    }
}

fn mass<D: Dim>(start: &Start<D>, i: usize) -> f64 {
    start.masses.get(i).map_or(1.0, |mass| f64::from(*mass))
}

/// The same steps in `f64`, looking at every pair.
///
/// # Panics
///
/// If a bond or hinge comes so close to breaking that rounding decides on which step it does. Everything
/// after that depends on it, so there would be nothing to compare.
fn reference<D: Dim>(rules: &Springs<D>, start: &Start<D>, steps: u32) -> State<D> {
    let half = f64::from(rules.time_step) / 2.0;
    let rate = std::f64::consts::LN_2 / f64::from(rules.half_life);
    let way = if rate > 0.0 {
        (1.0 - libm::exp(-rate * half)) / rate
    } else {
        half
    };
    let half_drift = |particle: &mut (D::PerAxis<f64>, D::PerAxis<f64>)| {
        drift(&rules.grid, particle, way);
        for axis in 0..D::AXES {
            particle.1[axis] *= libm::exp(-rate * half);
        }
    };
    let mut now = state(start);
    let mut broken = vec![false; start.bonds.len()];
    let mut parted = vec![false; start.hinges.len()];
    let too_long = |distance: f64, rest: f32| {
        let longest = f64::from(rest) * (1.0 + f64::from(rules.stretch));
        let far = distance / longest - 1.0;
        assert!(far.abs() > 1e-5, "too close to call: choose another start");
        far > 0.0
    };
    for _ in 0..steps {
        now.iter_mut().for_each(half_drift);
        let mut forces = vec![D::per_axis(|_| 0.0); now.len()];
        // Both particles of a pair feel the same force, in opposite directions.
        let mut push = |i: usize, j: usize, stiffness: f64, rest: f64| {
            let way = offset(&rules.grid, &now[i].0, &now[j].0);
            let distance = length::<D>(&way);
            let parting: f64 = (0..D::AXES)
                .map(|axis| (now[j].1[axis] - now[i].1[axis]) * way[axis] / distance)
                .sum();
            let force = stiffness * (distance - rest) + f64::from(rules.damping) * parting;
            for axis in 0..D::AXES {
                forces[i][axis] += force * way[axis] / distance;
                forces[j][axis] -= force * way[axis] / distance;
            }
        };
        for (bond, broken) in start.bonds.iter().zip(&mut broken) {
            let [i, j] = bond.ends.map(|end| end as usize);
            let distance = length::<D>(&offset(&rules.grid, &now[i].0, &now[j].0));
            *broken = *broken || too_long(distance, bond.length);
            if !*broken {
                let stiffness = f64::from(bond.stiffness) * f64::from(rules.stiffness);
                push(i, j, stiffness, f64::from(bond.length));
            }
        }
        let radius = f64::from(rules.grid.radius);
        for i in 0..now.len() {
            for j in 0..i {
                if length::<D>(&offset(&rules.grid, &now[i].0, &now[j].0)) < radius {
                    push(i, j, f64::from(rules.contact), radius);
                }
            }
        }
        for (hinge, parted) in start.hinges.iter().zip(&mut parted) {
            let [a, b, c] = hinge.row.map(|end| end as usize);
            let parts = [a, c].map(|end| offset(&rules.grid, &now[b].0, &now[end].0));
            let longer = length::<D>(&parts[0]).max(length::<D>(&parts[1]));
            *parted = *parted || too_long(longer, hinge.length);
            if !*parted {
                let stiffness = f64::from(hinge.stiffness) * f64::from(rules.stiffness);
                for axis in 0..D::AXES {
                    let force = stiffness * (parts[0][axis] + parts[1][axis]);
                    forces[a][axis] -= force;
                    forces[b][axis] += 2.0 * force;
                    forces[c][axis] -= force;
                }
            }
        }
        for (i, (p, v)) in now.iter_mut().enumerate() {
            if mass(start, i).is_infinite() {
                continue;
            }
            let mut pull = D::per_axis(|_| 0.0);
            if let Some(hand) = &rules.pull {
                let to = D::per_axis(|axis| f64::from(hand.at[axis]) - p[axis]);
                let along = D::per_axis(|axis| f64::from(hand.along[axis]));
                let deep: f64 = (0..D::AXES).map(|axis| to[axis] * along[axis]).sum();
                let to = D::per_axis(|axis| to[axis] - along[axis] * deep);
                let fade = (1.0 - length::<D>(&to) / f64::from(hand.reach)).max(0.0);
                pull = D::per_axis(|axis| {
                    let change = f64::from(hand.velocity[axis]) - v[axis];
                    (to[axis] * f64::from(hand.strength) + change * f64::from(hand.drag)) * fade
                });
            }
            for axis in 0..D::AXES {
                let gravity = f64::from(rules.gravity[axis]);
                v[axis] += (forces[i][axis] / mass(start, i) + gravity + pull[axis]) * 2.0 * half;
            }
        }
        now.iter_mut().for_each(half_drift);
    }
    now
}

/// Motion and springs. Not for walls, gravity or pulls.
fn energy<D: Dim>(rules: &Springs<D>, start: &Start<D>, now: &State<D>) -> f64 {
    let apart = |i: usize, j: usize| length::<D>(&offset(&rules.grid, &now[i].0, &now[j].0));
    let mut sum = 0.0;
    for (i, (_, v)) in now.iter().enumerate() {
        sum += mass(start, i) * libm::pow(length::<D>(v), 2.0) / 2.0;
        for j in 0..i {
            let short = (f64::from(rules.grid.radius) - apart(i, j)).max(0.0);
            sum += f64::from(rules.contact) * short * short / 2.0;
        }
    }
    for bond in &start.bonds {
        let long = apart(bond.ends[0] as usize, bond.ends[1] as usize) - f64::from(bond.length);
        sum += f64::from(bond.stiffness) * f64::from(rules.stiffness) * long * long / 2.0;
    }
    for hinge in &start.hinges {
        let [a, b, c] = hinge.row.map(|end| end as usize);
        let parts = [a, c].map(|end| offset(&rules.grid, &now[b].0, &now[end].0));
        let bent = length::<D>(&D::per_axis(|axis| parts[0][axis] + parts[1][axis]));
        sum += f64::from(hinge.stiffness) * f64::from(rules.stiffness) * bent * bent / 2.0;
    }
    sum
}

fn momentum<D: Dim>(start: &Start<D>, now: &State<D>) -> D::PerAxis<f64> {
    D::per_axis(|axis| {
        (0..now.len())
            .map(|i| mass(start, i) * now[i].1[axis])
            .sum()
    })
}

/// Two blocks that touch in the middle of a box of 12, with a spacing of 1, and stiff rows along
/// the first axis.
fn blocks<D: Dim>(grid: &GridSettings<D>) -> Start<D> {
    let start = Start::packed(grid, 1.0, |p| {
        let inside = (0..D::AXES).all(|axis| p[axis] > 3.0 && p[axis] < 9.0);
        inside.then_some(u32::from(p[0] > 6.0))
    })
    .tied(grid, 1.1, 300.0);
    let spacing = if D::AXES == 2 { 1.0 } else { SQRT_2 };
    let next = |i: u32| {
        let same = |j: &usize| {
            let there = |j: usize, axis: usize| f64::from(start.positions[j][axis]);
            start.species[*j] == start.species[i as usize]
                && (0..D::AXES).all(|axis| {
                    let way = there(*j, axis) - there(i as usize, axis);
                    (way - if axis == 0 { spacing } else { 0.0 }).abs() < 1e-3
                })
        };
        (0..start.positions.len()).find(same).map(|j| j as u32)
    };
    let rows: Vec<_> = (0..start.positions.len() as u32)
        .filter_map(|a| next(a).and_then(|b| next(b).map(|c| [a, b, c])))
        .collect();
    assert!(rows.len() > 5);
    rows.iter().fold(start, |start, row| {
        start.stiffened(row, spacing as f32, 40.0)
    })
}

fn matches_the_reference<D: Dim>() {
    let gpu = lavapipe();
    let mut rng = Rng::new(4, 0);
    for wrap in [false, true] {
        let mut rules = Springs {
            stiffness: 1.4,
            contact: 400.0,
            damping: 0.5,
            stretch: 1.0,
            gravity: D::vec(|axis| [1.0, -8.0, 2.0][axis]),
            half_life: 0.7,
            pull: Some(Pull {
                at: D::vec(|_| 4.0),
                // A line along z in 3D.
                along: D::vec(|axis| [0.0, 0.0, 1.0][axis]),
                reach: 3.0,
                strength: 30.0,
                drag: 2.0,
                velocity: D::vec(|axis| [3.0, 1.0, -2.0][axis]),
            }),
            ..plain::<D>(D::vec(|_| 12.0), 0.95, 0.005)
        };
        rules.grid.wrap = D::per_axis(|_| wrap);
        let mut start = blocks(&rules.grid).moving(6.0, &mut rng);
        start.masses = (0..start.positions.len())
            .map(|i| {
                if i % 9 == 0 {
                    f32::INFINITY
                } else {
                    1.0 + rng.next_f32()
                }
            })
            .collect();
        let steps = 200;
        let expected = reference(&rules, &start, steps);
        let got = run(&gpu, &rules, &start, steps, 40);
        let moved = largest(&differences(&rules.grid, &expected, &state(&start)));
        let error = largest(&differences(&rules.grid, &expected, &got));
        let gone = start.bonds.len()
            - start
                .bonds
                .iter()
                .filter(|bond| {
                    let [i, j] = bond.ends.map(|end| end as usize);
                    length::<D>(&offset(&rules.grid, &expected[i].0, &expected[j].0)) < 2.0
                })
                .count();
        println!(
            "{}D wrap {wrap}: {} particles, {} bonds, {gone} far apart, moved up to {moved:.2}, \
             off by {error:.1e}",
            D::AXES,
            start.positions.len(),
            start.bonds.len()
        );
        assert!(moved > 2.0 && gone > 5, "nothing happens");
        assert!(error < 2e-3, "off by {error}");
    }
}

#[test]
fn matches_the_reference_in_2d() {
    matches_the_reference::<D2>();
}

#[test]
fn matches_the_reference_in_3d() {
    matches_the_reference::<D3>();
}

/// Two particles on a spring swing with a period of 2 pi sqrt(m / k), where m is the reduced
/// mass. The steps make them swing faster, by an amount that is known exactly.
#[test]
fn a_pair_swings_as_calculated() {
    let gpu = lavapipe();
    let stiffness = 50.0;
    for (masses, reduced) in [
        ([1.0, 1.0], 0.5),
        ([2.0, 6.0], 1.5),
        ([4.0, f32::INFINITY], 4.0),
    ] {
        let start = Start::<D3> {
            positions: vec![[5.0, 5.0, 5.0].into(), [5.0, 6.2, 5.0].into()],
            velocities: vec![[0.0; 3].into(); 2],
            species: vec![0; 2],
            masses: masses.to_vec(),
            bonds: vec![Bond {
                ends: [0, 1],
                length: 1.0,
                stiffness,
            }],
            hinges: vec![],
        };
        let rate = libm::sqrt(f64::from(stiffness) / reduced);
        let mut slips = Vec::new();
        for per_period in [16.0, 32.0, 64.0] {
            let step = TAU / rate / per_period;
            let rules = plain::<D3>(Vec3::splat(10.0), 0.5, step as f32);
            // Two and a quarter periods, where the length changes fastest.
            let steps = (per_period * 2.25) as u32;
            let got = run(&gpu, &rules, &start, steps, steps);
            let long = length::<D3>(&offset(&rules.grid, &got[0].0, &got[1].0)) - 1.0;
            let phase = |rate: f64| 0.2 * libm::cos(rate * step * f64::from(steps));
            // Three steps in a row fit x0 - 2 x1 cos(faster * step) + x2 = 0.
            let faster = 2.0 / step * libm::asin(rate * step / 2.0);
            println!(
                "masses {masses:?}, {per_period} steps: {long:.6}, expected {:.6}",
                phase(faster)
            );
            assert!((long - phase(faster)).abs() < 2e-5, "now {long}");
            slips.push((long - phase(rate)).abs());
        }
        for pair in slips.windows(2) {
            let order = libm::log2(pair[0] / pair[1]);
            assert!((1.9..2.1).contains(&order), "order {order:.2}");
        }
    }
}

/// How a standing sound wave along x in a crystal without edges changes, if the particles swing
/// along `axis`. The square of its rate should be `squared_rate` for a stiffness and a mass of 1.
///
/// That is the sum of cos^2(angle) * (1 - cos(q * way)) over all bonds of a particle, where the
/// angle is between the bond and the axis, and the way is how far the bond goes along x. For long
/// waves in 2D this gives 9/8 and 3/8 of q^2 for pressure and shear, and with a density of
/// 2 / sqrt(3), a Young's modulus of 2 / sqrt(3) and a Poisson's ratio of 1/3.
fn sound<D: Dim>(cells: D::PerAxis<u32>, axis: usize, squared_rate: impl Fn(f64) -> f64) {
    let gpu = lavapipe();
    let flat = D::AXES == 2;
    let cell = D::vec(|axis| match (flat, axis) {
        (true, 0) => 1.0,
        (true, _) => 3.0_f32.sqrt(),
        (false, _) => SQRT_2 as f32,
    });
    let mut rules = plain::<D>(D::vec(|axis| cell[axis] * cells[axis] as f32), 0.8, 0.01);
    rules.grid.wrap = D::per_axis(|_| true);
    let stiffness = 100.0;
    let start = Start::packed(&rules.grid, 1.0, |_| Some(0)).tied(&rules.grid, 1.1, stiffness);
    let each = 2 * start.bonds.len() / start.positions.len();
    assert_eq!(each, if flat { 6 } else { 12 }, "bonds of each particle");

    let width = f64::from(rules.grid.size[0]);
    for waves in [1.0, 2.0] {
        let q = TAU * waves / width;
        let shape: Vec<f64> = start
            .positions
            .iter()
            .map(|p| libm::cos(q * f64::from(p[0])))
            .collect();
        let mut pressed = start.clone();
        for (p, shape) in pressed.positions.iter_mut().zip(&shape) {
            p[axis] += 0.004 * *shape as f32;
        }
        let rate = libm::sqrt(squared_rate(q) * f64::from(stiffness));
        let step = f64::from(rules.time_step);
        let faster = 2.0 / step * libm::asin(rate * step / 2.0);
        let quarter = (TAU / rate / step / 4.0).round() as u32;
        let mut particles = Particles::new(&gpu, rules.clone(), &pressed).expect("valid");
        for k in 1..=6 {
            advance(&gpu, &mut particles, quarter);
            let now = read(&gpu, &particles, &pressed);
            let origin = state(&start);
            // How much of the wave is left.
            let sum: f64 = (0..now.len())
                .map(|i| offset(&rules.grid, &origin[i].0, &now[i].0)[axis] * shape[i])
                .sum();
            let got = 2.0 * sum / now.len() as f64 / 0.004;
            let expected = libm::cos(faster * step * f64::from(quarter * k));
            println!(
                "{}D along {axis}, {waves} waves, {} steps: {got:.4}, expected {expected:.4}",
                D::AXES,
                quarter * k
            );
            assert!((got - expected).abs() < 0.01, "{got}, not {expected}");
        }
    }
}

#[test]
fn sound_in_a_flat_crystal_has_the_right_pitch() {
    // Two bonds along x, and four at 60 degrees that go half as far.
    let ways = |q: f64| (1.0 - libm::cos(q), 1.0 - libm::cos(q / 2.0));
    sound::<D2>([16, 3], 0, |q| 2.0 * ways(q).0 + ways(q).1);
    sound::<D2>([16, 3], 1, |q| 3.0 * ways(q).1);
}

#[test]
fn sound_in_a_deep_crystal_has_the_right_pitch() {
    // Eight bonds at 45 degrees to x, half of them across y. The other four go straight across.
    let way = |q: f64| 1.0 - libm::cos(q / SQRT_2);
    sound::<D3>([12, 3, 3], 0, |q| 4.0 * way(q));
    sound::<D3>([12, 3, 3], 1, |q| 2.0 * way(q));
}

/// In a chain that hangs still, every spring carries the weight of all links below it.
#[test]
fn a_hanging_chain_stretches_as_calculated() {
    let gpu = lavapipe();
    let (links, stiffness, gravity) = (12_u32, 400.0, 9.81);
    let rules = Springs {
        gravity: Vec2::new(0.0, -gravity),
        half_life: 0.05,
        ..plain::<D2>(Vec2::splat(20.0), 0.3, 0.01)
    };
    let mut start = Start::<D2>::default();
    for i in 0..=links {
        start.positions.push(Vec2::new(10.0, 19.0 - i as f32));
        start.velocities.push(Vec2::ZERO);
        start.species.push(0);
        start.masses.push(if i == 0 { f32::INFINITY } else { 1.5 });
    }
    let start = start.tied(&rules.grid, 1.1, stiffness);
    assert_eq!(start.bonds.len(), links as usize);
    let end = run(&gpu, &rules, &start, 20_000, 1000);
    for i in 0..links as usize {
        let long = end[i].0[1] - end[i + 1].0[1];
        let below = f64::from(links) - i as f64;
        let expected = 1.0 + below * 1.5 * f64::from(gravity) / f64::from(stiffness);
        assert!(
            (long - expected).abs() < 1e-4,
            "link {i}: {long}, not {expected}"
        );
    }
}

fn conserves<D: Dim>() {
    let gpu = lavapipe();
    let mut rules = Springs {
        contact: 300.0,
        ..plain::<D>(D::vec(|_| 12.0), 0.95, 0.004)
    };
    // Nothing may bounce off a wall.
    rules.grid.wrap = D::per_axis(|_| true);
    let mut start = blocks(&rules.grid).moving(0.5, &mut Rng::new(3, 0));
    for (v, species) in start.velocities.iter_mut().zip(&start.species) {
        // The blocks run into each other.
        v[0] += if *species == 0 { 1.5 } else { -1.0 };
    }
    let before = (
        energy(&rules, &start, &state(&start)),
        momentum(&start, &state(&start)),
    );
    let mut particles = Particles::new(&gpu, rules.clone(), &start).expect("valid");
    let mut worst: f64 = 0.0;
    for _ in 0..20 {
        advance(&gpu, &mut particles, 500);
        let now = read(&gpu, &particles, &start);
        worst = worst.max((energy(&rules, &start, &now) / before.0 - 1.0).abs());
        let after = momentum(&start, &now);
        for axis in 0..D::AXES {
            let lost = (after[axis] - before.1[axis]).abs() / start.positions.len() as f64;
            assert!(lost < 2e-5, "lost {lost} along {axis}");
        }
    }
    println!("{}D: energy changes by up to {worst:.1e}", D::AXES);
    assert!(worst < 0.01, "energy changes by {worst}");
}

#[test]
fn energy_and_momentum_stay_in_2d() {
    conserves::<D2>();
}

#[test]
fn energy_and_momentum_stay_in_3d() {
    conserves::<D3>();
}

/// A stiff row that is held at both ends swings like a beam: with the squared rate
/// `B / m (2 / d)^4 sin^4(pi / 2 n)`, for a bending stiffness `B`, a mass `m` for each unit of
/// length, and `n` parts of the length `d`. For many parts that is what textbooks say.
#[test]
fn a_stiff_row_swings_like_a_beam() {
    let gpu = lavapipe();
    let (parts, spacing) = (16_u32, 0.25);
    let (bending, mass) = (3.0, 0.5);
    let places = || (0..=parts).map(|i| f64::from(i) * spacing + 1.0);
    let shape = |at: f64| libm::sin(PI * (at - 1.0) / spacing / f64::from(parts));
    let mut start = Start::<D3> {
        positions: places()
            .map(|x| Vec3::new(3.0, x as f32, 3.0 + 0.1 * shape(x) as f32))
            .collect(),
        velocities: vec![Vec3::ZERO; parts as usize + 1],
        species: vec![0; parts as usize + 1],
        masses: vec![mass * spacing as f32; parts as usize + 1],
        ..Start::default()
    };
    start.masses[0] = f32::INFINITY;
    start.masses[parts as usize] = f32::INFINITY;
    let row: Vec<_> = (0..=parts).collect();
    let start = start.stiffened(&row, spacing as f32, bending);
    let beam =
        libm::pow(PI / spacing / f64::from(parts), 2.0) * libm::sqrt(f64::from(bending / mass));
    let fold = 2.0 / spacing * libm::sin(PI / 2.0 / f64::from(parts));
    let rate = fold * fold * libm::sqrt(f64::from(bending / mass));
    println!("{rate:.4} for these parts, {beam:.4} for a beam");
    assert!((rate / beam - 1.0).abs() < 0.01);
    let mut rules = plain::<D3>(Vec3::splat(6.0), 0.1, 1.0);
    rules.time_step = 0.5 * rules.longest_time_step(&start);
    let steps = (2.25 * TAU / rate / f64::from(rules.time_step)) as u32;
    let got = run(&gpu, &rules, &start, steps, steps);
    let step = f64::from(rules.time_step);
    let faster = 2.0 / step * libm::asin(rate * step / 2.0);
    let left = 0.1 * libm::cos(faster * step * f64::from(steps));
    for (at, (place, _)) in places().zip(&got) {
        let expected = left * shape(at);
        assert!(
            (place[2] - 3.0 - expected).abs() < 1e-4,
            "{place:?}, not {expected}"
        );
        assert!((place[1] - at).abs() < 1e-5);
    }
}

#[test]
fn hinges_break_when_stretched_too_far() {
    let gpu = lavapipe();
    let rules = Springs {
        stretch: 0.5,
        ..plain::<D2>(Vec2::splat(20.0), 0.2, 0.01)
    };
    for (apart, breaks) in [(1.45, false), (1.55, true)] {
        let start = Start::<D2> {
            positions: vec![
                [8.0, 8.0].into(),
                [9.0, 8.0].into(),
                [9.0, 8.0 + apart].into(),
            ],
            velocities: vec![[0.5, 0.0].into(); 3],
            species: vec![0; 3],
            ..Start::default()
        };
        for row in [[0, 1, 2], [2, 1, 0]] {
            let start = start.clone().stiffened(&row, 1.0, 0.1);
            let got = run(&gpu, &rules, &start, 100, 10);
            let still = got.iter().all(|(_, v)| v[0] == 0.5 && v[1] == 0.0);
            assert_eq!(still, breaks, "{apart}: {got:?}");
        }
    }
}

#[test]
fn bonds_break_when_stretched_too_far() {
    let gpu = lavapipe();
    let rules = Springs {
        stretch: 0.5,
        ..plain::<D2>(Vec2::splat(20.0), 0.2, 0.01)
    };
    for (apart, breaks) in [(1.45, false), (1.55, true)] {
        let start = Start::<D2> {
            positions: vec![[8.0, 8.0].into(), [8.0, 8.0 + apart].into()],
            velocities: vec![[0.5, 0.0].into(); 2],
            species: vec![0; 2],
            bonds: vec![Bond {
                ends: [1, 0],
                length: 1.0,
                stiffness: 20.0,
            }],
            ..Start::default()
        };
        let got = run(&gpu, &rules, &start, 100, 10);
        let long = got[1].0[1] - got[0].0[1];
        let still = got.iter().all(|(_, v)| v[0] == 0.5 && v[1] == 0.0);
        assert_eq!(still, breaks, "{apart}: now {long} apart, {got:?}");
    }
}

/// At the longest time step allowed, a crowd of springs goes on without flying apart.
#[test]
fn the_longest_time_step_is_stable() {
    let gpu = lavapipe();
    for damping in [0.0, 5.0] {
        let mut rules = Springs {
            contact: 300.0,
            damping,
            ..plain::<D3>(Vec3::splat(12.0), 0.95, 0.001)
        };
        rules.grid.wrap = [true; 3];
        let start = blocks(&rules.grid).moving(0.5, &mut Rng::new(3, 0));
        rules.time_step = rules.longest_time_step(&start);
        let before = energy(&rules, &start, &state(&start));
        let after = energy(&rules, &start, &run(&gpu, &rules, &start, 4000, 500));
        println!(
            "damping {damping}: step {:.4}, energy {before:.3}, then {after:.3}",
            rules.time_step
        );
        assert!(after < before * 1.5, "energy {before}, then {after}");

        rules.time_step *= 1.01;
        assert!(matches!(
            Particles::new(&gpu, rules, &start),
            Err(ParticleError::TimeStep { .. })
        ));
    }
}

#[test]
fn runs_do_not_differ() {
    let gpu = lavapipe();
    let rules = Springs {
        contact: 300.0,
        damping: 0.3,
        stretch: 0.1,
        gravity: Vec3::new(0.0, -9.0, 0.0),
        ..plain::<D3>(Vec3::splat(12.0), 0.95, 0.004)
    };
    let start = blocks(&rules.grid).moving(4.0, &mut Rng::new(3, 0));
    let first = run(&gpu, &rules, &start, 240, 240);
    for at_once in [240, 60, 1] {
        assert!(
            run(&gpu, &rules, &start, 240, at_once) == first,
            "{at_once} at once"
        );
    }
}

/// All pairs of a scattered crowd that are close, found the slow way.
fn ties_all_pairs<D: Dim>(size: f32, reach: f32) {
    let mut rng = Rng::new(2, 0);
    for wrap in [false, true] {
        let grid = GridSettings::<D> {
            lower: D::vec(|_| -2.0),
            size: D::vec(|_| size),
            wrap: D::per_axis(|_| wrap),
            radius: 1.0,
        };
        let start = Start::scattered(&grid, 500, 2, &mut rng).tied(&grid, reach, 7.0);
        let all = state(&start);
        let mut expected = Vec::new();
        for i in 0..all.len() {
            for j in i + 1..all.len() {
                let apart = length::<D>(&offset(&grid, &all[i].0, &all[j].0));
                if apart < f64::from(reach) && start.species[i] == start.species[j] {
                    expected.push([i as u32, j as u32]);
                }
            }
        }
        let got: Vec<_> = start.bonds.iter().map(|bond| bond.ends).collect();
        println!("{}D size {size} wrap {wrap}: {} bonds", D::AXES, got.len());
        assert!(!got.is_empty());
        assert!(got == expected, "size {size} wrap {wrap}");
    }
}

#[test]
fn everything_close_is_tied() {
    // Few cells and many.
    for (size, reach) in [(3.0, 1.2), (5.0, 1.6), (20.0, 1.0)] {
        ties_all_pairs::<D2>(size, reach);
        ties_all_pairs::<D3>(size, reach + 0.3);
    }
}

#[test]
fn packing_is_as_tight_as_it_gets() {
    let flat = plain::<D2>(Vec2::splat(30.0), 1.0, 0.1).grid;
    let deep = plain::<D3>(Vec3::splat(12.0), 1.0, 0.1).grid;
    // Discs with a diameter of the spacing, and balls.
    for (count, size, area, share) in [
        (
            Start::packed(&flat, 0.5, |_| Some(0)).positions.len(),
            900.0,
            PI * 0.25 * 0.25,
            PI / libm::sqrt(12.0),
        ),
        (
            Start::packed(&deep, 0.5, |_| Some(0)).positions.len(),
            1728.0,
            4.0 / 3.0 * PI * 0.25 * 0.25 * 0.25,
            PI / libm::sqrt(18.0),
        ),
    ] {
        let covered = count as f64 * area / size;
        assert!(
            (covered / share - 1.0).abs() < 0.03,
            "{covered}, not {share}"
        );
    }
}

#[test]
fn joining_keeps_masses_bonds_and_hinges() {
    let grid = plain::<D2>(Vec2::splat(9.0), 1.0, 0.1).grid;
    let block = || Start::packed(&grid, 1.0, |p| (p.x < 2.0).then_some(0)).tied(&grid, 1.1, 5.0);
    let mut heavy = block().stiffened(&[0, 1, 3], 1.0, 2.0);
    let (count, bonds) = (heavy.positions.len(), heavy.bonds.len());
    heavy.masses = vec![3.0; count];
    let both = block().with(heavy);
    assert_eq!(both.masses, [vec![1.0; count], vec![3.0; count]].concat());
    assert_eq!(both.bonds.len(), 2 * bonds);
    for (first, second) in both.bonds[..bonds].iter().zip(&both.bonds[bonds..]) {
        assert_eq!(first.ends.map(|end| end + count as u32), second.ends);
    }
    let row = [0, 1, 3].map(|end| end + count as u32);
    let (length, stiffness) = (1.0, 2.0);
    let hinge = Hinge {
        row,
        length,
        stiffness,
    };
    assert_eq!(both.hinges, [hinge]);
}

#[test]
fn impossible_settings_are_refused() {
    let gpu = lavapipe();
    let good = plain::<D2>(Vec2::splat(9.0), 1.0, 0.01);
    let start = Start::packed(&good.grid, 1.0, |_| Some(0)).tied(&good.grid, 1.1, 5.0);
    let bad = |change: fn(&mut Springs<D2>)| {
        let mut rules = good.clone();
        change(&mut rules);
        rules
    };
    let pull = Pull::<D2> {
        at: Vec2::ZERO,
        along: Vec2::ZERO,
        reach: 1.0,
        strength: 1.0,
        drag: 0.0,
        velocity: Vec2::ZERO,
    };
    for (expected, rules) in [
        ("stiffness", bad(|r| r.stiffness = f32::INFINITY)),
        ("contact", bad(|r| r.contact = -1.0)),
        ("damping", bad(|r| r.damping = f32::NAN)),
        ("stretch", bad(|r| r.stretch = 0.0)),
        ("gravity", bad(|r| r.gravity.y = f32::NAN)),
        ("half_life", bad(|r| r.half_life = 0.0)),
        ("time_step", bad(|r| r.time_step = 0.0)),
        (
            "pull.reach",
            Springs {
                pull: Some(Pull { reach: 0.0, ..pull }),
                ..good.clone()
            },
        ),
    ] {
        match Particles::new(&gpu, rules, &start) {
            Err(ParticleError::Setting { name, .. }) => assert_eq!(name, expected),
            other => panic!("{expected}: {:?}", other.err()),
        }
    }

    let refused = |change: fn(&mut Start<D2>)| {
        let mut start = start.clone();
        change(&mut start);
        Particles::new(&gpu, good.clone(), &start).err()
    };
    assert!(matches!(
        refused(|s| s.masses = vec![1.0]),
        Some(ParticleError::Lengths { masses: 1, .. })
    ));
    assert!(matches!(
        refused(|s| s.masses = vec![0.0; s.positions.len()]),
        Some(ParticleError::Mass(0, _))
    ));
    for change in [
        (|s| s.bonds[3].ends[1] = 9999) as fn(&mut Start<D2>),
        |s| s.bonds[3].ends[1] = s.bonds[3].ends[0],
        |s| s.bonds[3].length = 0.0,
        |s| s.bonds[3].stiffness = -1.0,
    ] {
        assert!(matches!(refused(change), Some(ParticleError::Bond(3, _))));
    }
    for (row, length, stiffness) in [
        ([1, 2, 9999], 1.0, 1.0),
        ([1, 2, 1], 1.0, 1.0),
        ([1, 2, 3], 0.0, 1.0),
        ([1, 2, 3], 1.0, f32::NAN),
    ] {
        let mut start = start.clone();
        start.hinges = vec![Hinge {
            row,
            length,
            stiffness,
        }];
        let refused = Particles::new(&gpu, good.clone(), &start).err();
        assert!(matches!(refused, Some(ParticleError::Hinge(0, _))));
    }
}
