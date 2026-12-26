//! Measuring, drawing and changing gas while it moves.

use std::f64::consts::TAU;

use ferron_blackhole::cells::{Cell, CellGrid};
use ferron_blackhole::rays::{Kerr, Place};
use ferron_gpu::{GpuContext, read_buffer};
use ferron_plasma::known::Torus;
use ferron_plasma::{
    Arrows, CellWriter, Edge, Hole, Look, Plain, Plasma, Poke, Quantity, Settings, Start, State,
};

#[path = "shared/run.rs"]
mod shared;

use shared::{gas, gpu, numbers, start, steps, until};

fn swirl([x, y, z]: [f64; 3]) -> State {
    State {
        density: 1.0 + 0.3 * libm::sin(TAU * (x + z)),
        pressure: 0.5 + 0.1 * libm::cos(TAU * y),
        speed: [
            0.1 - 0.4 * libm::sin(TAU * y),
            0.5 * libm::sin(TAU * x),
            0.2 * libm::sin(TAU * (x + y)),
        ],
        field: [0.0; 3],
    }
}

fn twist([x, y, z]: [f64; 3]) -> [f64; 3] {
    [
        0.05 * libm::cos(TAU * (y + z)),
        0.02 * libm::sin(TAU * z),
        0.05 * libm::cos(2.0 * TAU * x) + 0.1 * libm::cos(TAU * y),
    ]
}

const RING: Torus = Torus::COMPARED;

fn hole(cells: [u32; 3]) -> Settings {
    Settings::hole(Hole {
        cells,
        spin: RING.spin,
        inner: 1.2,
        outer: 40.0,
        squeeze: 0.4,
        beyond: Edge::Open,
    })
}

fn ring([r, theta, phi]: [f64; 3]) -> State {
    let mut gas = RING.at(r, theta).unwrap_or_default();
    gas.pressure *= 1.0 + 0.04 * libm::sin(2.0 * phi);
    gas
}

/// Loops of field in the ring.
fn loops([r, theta, _]: [f64; 3]) -> [f64; 3] {
    let gas = RING.at(r, theta).unwrap_or_default();
    [0.0, 0.0, 2.0 * (gas.density - 0.2).max(0.0)]
}

/// Mass, momentum, energy and entropy are those that the plain version adds up, and closed space
/// keeps them.
#[test]
fn totals() {
    let gpu = gpu();
    let flat = Start::new(&swirl).potential(&twist).field([0.2, 0.1, 0.3]);
    let around = Start::new(&ring).potential(&loops);
    for (name, settings, begin, closed) in [
        ("2D", Settings::slow([32, 24, 1], 1.0 / 24.0), &flat, true),
        ("3D", Settings::slow([16, 12, 8], 1.0 / 12.0), &flat, true),
        ("fast", Settings::fast([16, 12, 8], 1.0 / 12.0), &flat, true),
        ("hole 2D", hole([32, 24, 1]), &around, false),
        ("hole 3D", hole([24, 16, 16]), &around, false),
    ] {
        let mut plasma = start(&gpu, settings, begin);
        let plain = Plain::<f64>::new(settings, begin, 4).expect("the settings are fine");
        let first = plasma.read_totals(&gpu).expect("the device works");
        let list = |all: &ferron_plasma::Totals| {
            let [x, y, z] = all.momentum;
            [all.mass, x, y, z, all.energy, all.entropy]
        };
        let size = first.mass.max(first.energy);
        let far = |a: [f64; 6], b: [f64; 6]| {
            a.iter()
                .zip(b)
                .fold(0.0, |most, (a, b)| f64::max(most, libm::fabs(a - b)))
                / size
        };
        let off = far(list(&first), plain.totals());
        if let Some(mass) = mass_in(&gpu, &plasma, settings) {
            assert!(libm::fabs(first.mass / mass - 1.0) < 1e-6);
        }
        steps(&gpu, &mut plasma, 100);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        plasma.encode_totals(&gpu, &mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
        let last = plasma.take_totals(&gpu, true).expect("the device works");
        let last = last.expect("they were asked for");
        assert_eq!(last.divergence, 0.0);
        let mut after = list(&last);
        after[5] = first.entropy;
        let change = far(after, list(&first));
        println!(
            "{name}: off by {off:.1e}, changed by {change:.1e} in 100 steps, field {:.3} and heat \
             {:.3} of {:.3}, entropy {:.5} to {:.5}",
            last.field, last.heat, last.energy, first.entropy, last.entropy
        );
        // Around a hole gas falls in, and some fills the empty space.
        assert!(!closed || change < 1e-6 && last.entropy > first.entropy * (1.0 - 1e-6));
        assert!(off < 2e-6, "{name}");
        assert!(first.field > 0.0 && first.heat > 0.0);
    }
}

/// The mass in flat space from the density alone, for slow gas.
fn mass_in(gpu: &GpuContext, plasma: &Plasma, settings: Settings) -> Option<f64> {
    let ferron_plasma::World::Flat { spacing, cells, .. } = settings.world else {
        return None;
    };
    let volume: f64 = cells
        .iter()
        .map(|cells| if *cells == 1 { 1.0 } else { spacing })
        .product();
    let heavy = |q: &State| {
        let slide: f64 = q.speed.iter().map(|part| part * part).sum();
        q.density * libm::sqrt(1.0 + if settings.fast { slide } else { 0.0 })
    };
    Some(gas(gpu, plasma).iter().map(heavy).sum::<f64>() * volume)
}

fn picture(gpu: &GpuContext, plasma: &mut Plasma, quantity: Quantity, arrows: Arrows) -> Vec<f32> {
    let cells: u32 = plasma.cells().iter().product();
    let stride = if arrows == Arrows::None { 1 } else { 4 };
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let look = Look { quantity, arrows };
    let buffer = plasma.encode_look(gpu, &mut encoder, look).clone();
    gpu.queue.submit(Some(encoder.finish()));
    read_buffer(gpu, &buffer, (cells * stride) as usize).expect("the device works")
}

/// Every number to draw is what the gas says.
#[test]
fn pictures() {
    let gpu = gpu();
    let begin = Start::new(&swirl).potential(&twist).field([0.2, 0.1, 0.3]);
    for (cells, fast) in [
        ([32_u32, 24, 1], false),
        ([16, 12, 8], false),
        ([32, 24, 1], true),
    ] {
        let d = 1.0 / 24.0;
        let settings = if fast {
            Settings::fast(cells, d)
        } else {
            Settings::slow(cells, d)
        };
        let mut plasma = start(&gpu, settings, &begin);
        steps(&gpu, &mut plasma, 5);
        let all = gas(&gpu, &plasma);
        let at = |[i, j, k]: [i64; 3]| {
            let [x, y, z] = [(i, 0), (j, 1), (k, 2)]
                .map(|(at, axis)| at.rem_euclid(i64::from(cells[axis])) as usize);
            all[(z * cells[1] as usize + y) * cells[0] as usize + x]
        };
        let curl = |place: [i64; 3], of: fn(&State) -> [f64; 3]| {
            let grow = |axis: usize, part: usize| {
                let (mut a, mut b) = (place, place);
                a[axis] -= 1;
                b[axis] += 1;
                (of(&at(b))[part] - of(&at(a))[part]) / (2.0 * d)
            };
            let all = [
                grow(1, 2) - grow(2, 1),
                grow(2, 0) - grow(0, 2),
                grow(0, 1) - grow(1, 0),
            ];
            if cells[2] == 1 {
                all[2]
            } else {
                libm::sqrt(all.iter().map(|part| part * part).sum())
            }
        };
        let square = |q: &State| {
            let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let time = dot(q.speed, q.field);
            if fast {
                (dot(q.field, q.field) + time * time) / (1.0 + dot(q.speed, q.speed))
            } else {
                dot(q.field, q.field)
            }
        };
        let speed = |q: &State| libm::sqrt(q.speed.iter().map(|part| part * part).sum());
        for quantity in [
            Quantity::Density,
            Quantity::Pressure,
            Quantity::Temperature,
            Quantity::Speed,
            Quantity::Field,
            Quantity::Beta,
            Quantity::Magnetisation,
            Quantity::Current,
            Quantity::Turning,
            Quantity::Across,
        ] {
            let found = picture(&gpu, &mut plasma, quantity, Arrows::None);
            let with = picture(&gpu, &mut plasma, quantity, Arrows::Field);
            let (mut off, mut size) = (0.0, 0.0);
            for (n, q) in all.iter().enumerate() {
                let n = n as i64;
                let [w, h] = [i64::from(cells[0]), i64::from(cells[1])];
                let place = [n % w, n / w % h, n / w / h];
                let exact = match quantity {
                    Quantity::Density => q.density,
                    Quantity::Pressure => q.pressure,
                    Quantity::Temperature => q.pressure / q.density,
                    Quantity::Speed => speed(q),
                    Quantity::Field => libm::sqrt(square(q)),
                    Quantity::Beta => q.pressure / (0.5 * square(q)),
                    Quantity::Magnetisation => square(q) / q.density,
                    Quantity::Current => curl(place, |q| q.field),
                    Quantity::Turning => curl(place, |q| q.speed),
                    Quantity::Across => q.field[2],
                };
                let n = n as usize;
                off = f64::max(off, libm::fabs(f64::from(found[n]) - exact));
                size = f64::max(size, libm::fabs(exact));
                assert_eq!(found[n], with[4 * n]);
                for k in 0..3 {
                    assert_eq!(f64::from(with[4 * n + 1 + k]), q.field[k]);
                }
            }
            println!("{cells:?} fast {fast} {quantity:?}: off by {off:.1e} of {size:.2}");
            assert!(off < 3e-6 * size, "{quantity:?}");
        }
        let with = picture(&gpu, &mut plasma, Quantity::Density, Arrows::Speed);
        for (four, q) in with.chunks(4).zip(&all) {
            assert_eq!([four[1], four[2], four[3]].map(f64::from), q.speed);
        }
    }
}

/// Stirring adds what it says, where it says, and leaves the field without ends.
#[test]
fn stirring() {
    let gpu = gpu();
    let still = |_: [f64; 3]| State {
        density: 1.0,
        pressure: 1.0,
        ..State::default()
    };
    let radius = 0.25;
    for (cells, name) in [([64_u32, 48, 1], "2D"), ([40, 32, 32], "3D")] {
        let d = 1.0 / f64::from(cells[1]);
        // Next to an edge, so that some of it comes out at the other end.
        let at = [0.1, 0.5, 0.5];
        let mut plasma = start(
            &gpu,
            Settings::slow(cells, d),
            &Start::new(&still).field([0.1, 0.0, 0.0]),
        );
        let poke = Poke {
            at,
            radius,
            push: [0.5, -0.25, 0.1],
            heat: 0.7,
            mass: -0.4,
            ring: [0.3, 0.2, 1.0],
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        plasma.poke(&gpu, &mut encoder, poke);
        gpu.queue.submit(Some(encoder.finish()));
        let mut off = [0.0_f64; 2];
        for (place, q) in plasma.places().zip(gas(&gpu, &plasma)) {
            let mut away: [f64; 3] = std::array::from_fn(|k| {
                let long = f64::from(cells[k]) * d;
                let far = place[k] - at[k];
                far - long * libm::round(far / long)
            });
            if cells[2] == 1 {
                away[2] = 0.0;
            }
            let bell = libm::exp(-away.iter().map(|x| x * x).sum::<f64>() / (radius * radius));
            let exact = State {
                density: libm::exp(-0.4 * bell),
                pressure: libm::exp(0.7 * bell),
                speed: poke.push.map(|part| part * bell),
                field: {
                    let [a, b, c] = poke.ring;
                    let by = -2.0 / radius * bell;
                    let [x, y, z] = away;
                    [
                        0.1 + by * (y * c - z * b),
                        by * (z * a - x * c),
                        by * (x * b - y * a),
                    ]
                },
            };
            for (k, (a, b)) in numbers(&q).iter().zip(numbers(&exact)).enumerate() {
                let kind = usize::from(k > 4);
                off[kind] = off[kind].max(libm::fabs(a - b));
            }
        }
        println!(
            "{name}: gas is off by {:.1e} and field by {:.4}",
            off[0], off[1]
        );
        assert!(off[0] < 1e-6 && off[1] < 0.02);
        assert_eq!(plasma.read_divergence(&gpu).expect("the device works"), 0);
        // And it goes on.
        until(&gpu, &mut plasma, 0.1);
        assert!(gas(&gpu, &plasma).iter().all(|q| q.density > 0.0));
        assert_eq!(plasma.read_divergence(&gpu).expect("the device works"), 0);
    }
}

/// Far away from the hole, space is almost flat, and the same holds there.
#[test]
fn stirring_around_a_hole() {
    let gpu = gpu();
    let mut settings = hole([96, 64, 64]);
    settings.least = [1e-3, 1e-3];
    let still = |_: [f64; 3]| State {
        density: 1.0,
        pressure: 1.0,
        ..State::default()
    };
    let begin = Start::new(&still);
    let mut plasma = start(&gpu, settings, &begin);
    let before = gas(&gpu, &plasma);
    let at = [18.0, -9.0, 5.0];
    let radius = 6.0;
    let poke = Poke {
        at,
        radius,
        push: [0.3, -0.2, 0.1],
        heat: 0.5,
        mass: 0.5,
        ring: [0.3, 0.2, 1.0],
    };
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    plasma.poke(&gpu, &mut encoder, poke);
    gpu.queue.submit(Some(encoder.finish()));
    let mut off = [0.0_f64; 3];
    for ((place, q), old) in plasma.places().zip(gas(&gpu, &plasma)).zip(before) {
        let [r, theta, phi] = place;
        let (s, c) = (libm::sin(theta), libm::cos(theta));
        let (sp, cp) = (libm::sin(phi), libm::cos(phi));
        let ways = [[s * cp, s * sp, c], [c * cp, c * sp, -s], [-sp, cp, 0.0]];
        let away: [f64; 3] = std::array::from_fn(|k| r * ways[0][k] - at[k]);
        let bell = libm::exp(-away.iter().map(|x| x * x).sum::<f64>() / (radius * radius));
        let along = |v: [f64; 3]| ways.map(|w| w[0] * v[0] + w[1] * v[1] + w[2] * v[2]);
        let push = along(poke.push);
        off[0] = off[0].max(libm::fabs(q.density / libm::exp(0.5 * bell) - 1.0));
        let [a, b, c] = poke.ring;
        let by = -2.0 / radius * bell;
        let [x, y, z] = away;
        let field = along([
            by * (y * c - z * b),
            by * (z * a - x * c),
            by * (x * b - y * a),
        ]);
        if r < 2.0 {
            continue;
        }
        for k in 0..3 {
            let change = q.speed[k] - old.speed[k];
            off[1] = off[1].max(libm::fabs(change - push[k] * bell));
            // Less of it fits into space that is stretched.
            let stretch = libm::sqrt(1.0 + 2.0 / r);
            off[2] = off[2].max(libm::fabs(q.field[k] * stretch - field[k]));
        }
    }
    println!("off by {off:.4?}");
    assert!(off[0] < 1e-5 && off[1] < 1e-5 && off[2] < 0.05);
    assert_eq!(plasma.read_divergence(&gpu).expect("the device works"), 0);
}

/// The cells for `ferron-blackhole` say the same about the gas as this crate does: its four-velocity
/// has the angular momentum of the ring, and its field that of the potential.
#[test]
fn cells_for_the_picture_of_a_hole() {
    let gpu = gpu();
    let counts = [48, 32, 16];
    let settings = hole(counts);
    let begin = Start::new(&ring).potential(&loops);
    let mut plasma = start(&gpu, settings, &begin);
    let grid = CellGrid {
        inner: 1.2,
        outer: 40.0,
        counts,
        squeeze: 0.4,
    };
    let len = grid.len();
    let target = gpu.storage_buffer("cells", len as u32 * 16);
    let writer = CellWriter::new(&gpu, &plasma, &target);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    writer.encode(&gpu, &mut encoder, &mut plasma, 1);
    gpu.queue.submit(Some(encoder.finish()));
    let cells: Vec<Cell> = read_buffer(&gpu, &target, 2 * len).expect("the device works");
    assert!(cells[..len].iter().all(|cell| *cell == Cell::default()));
    let fields = picture(&gpu, &mut plasma, Quantity::Field, Arrows::None);
    let speeds = picture(&gpu, &mut plasma, Quantity::Speed, Arrows::None);
    let kerr = Kerr { spin: RING.spin };
    let mut off = [0.0_f64; 4];
    let mut inside = vec![];
    for k in 0..counts[2] {
        for j in 0..counts[1] {
            for i in 0..counts[0] {
                let (r, theta, phi) = grid.middle([i, j, k]);
                let n = grid.index(0, [i, j, k]);
                let place = Place::new(0.0, r, theta, phi);
                let cell = cells[len + n];
                let (u, b) = cell.vectors(kerr, &place);
                let square = kerr.dot(&place, b, b);
                let lapse = 1.0 / libm::sqrt(1.0 + 2.0 * r / kerr.sigma(r, libm::cos(theta)));
                let fast = libm::sqrt((lapse * u.x * lapse * u.x - 1.0).max(0.0));
                let known = f64::from(fields[n]);
                off[0] = off[0].max(libm::fabs(libm::sqrt(square.max(0.0)) - known));
                off[1] = off[1].max(libm::fabs(fast - f64::from(speeds[n])));
                let exact = ring([r, theta, phi]);
                off[2] = off[2].max(libm::fabs(f64::from(cell.energy) - 3.0 * exact.pressure));
                if exact.density > 0.1 {
                    let lower = kerr.metric(r, libm::cos(theta)) * u;
                    inside.push(u.x * lower.w * libm::sin(theta));
                }
            }
        }
    }
    inside.sort_by(f64::total_cmp);
    let [least, most] = [inside[0], inside[inside.len() - 1]];
    println!(
        "field off by {:.1e}, speed by {:.1e}, heat by {:.1e}, u^t u_φ from {least:.6} to \
         {most:.6} in {} cells",
        off[0],
        off[1],
        off[2],
        inside.len()
    );
    assert!(inside.len() > 100 && off[0] < 1e-6 && off[1] < 1e-6 && off[2] < 1e-6);
    // By hand, from the radius of the largest pressure.
    assert!(most - least < 1e-5 && most > 4.0 && most < 4.7);
}

/// What comes back some frames later is what waiting for it gives.
#[test]
fn numbers_some_frames_later() {
    let gpu = gpu();
    let counts = [32, 16, 8];
    let begin = Start::new(&ring).potential(&loops);
    let mut plasma = start(&gpu, hole(counts), &begin);
    plasma.watch(&gpu, 2.0, 2);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    plasma.encode(&gpu, &mut encoder, 10);
    plasma.encode_progress(&gpu, &mut encoder);
    plasma.encode_falls(&gpu, &mut encoder);
    plasma.encode_row(&gpu, &mut encoder, [7, 3]);
    gpu.queue.submit(Some(encoder.finish()));
    let progress = plasma.take_progress(&gpu, true).expect("the device works");
    let falls = plasma.take_falls(&gpu, true).expect("the device works");
    let row = plasma.take_row(&gpu, true).expect("the device works");
    let known = plasma.read_progress(&gpu).expect("the device works");
    assert!(known.steps == 10 && progress == Some(known));
    let known = plasma.read_falls(&gpu).expect("the device works");
    assert!(known.len() == 5 && falls == Some(known));
    let gas = plasma.read_gas(&gpu).expect("the device works");
    let first = (3 * 16 + 7) * 32;
    assert_eq!(row.as_deref(), Some(&gas[first..first + 32]));
    // Nothing else is on its way.
    let after = plasma.take_row(&gpu, true).expect("the device works");
    assert!(after.is_none());
}
