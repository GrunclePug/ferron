//! Experiments whose outcome is known. The tests run small ones, and
//! `examples/known_answers.rs` larger ones for the tables in the docs.

use std::f64::consts::TAU;

use ferron_core::{Dim, Rng};
use ferron_gpu::GpuContext;
use ferron_materials::glam::DVec3;
use ferron_materials::{
    Contact, Grain, Law, Material, Matter, MatterSettings, Obstacle, Piece, Shape, Start,
};

/// Take `steps` steps and wait for them.
pub fn run<D: Dim>(gpu: &GpuContext, matter: &mut Matter<D>, steps: u32) {
    let mut left = steps;
    while left > 0 {
        let now = left.min(200);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        matter.encode(gpu, &mut encoder, now);
        gpu.queue.submit(Some(encoder.finish()));
        left -= now;
    }
    gpu.wait_idle().expect("the device works");
}

pub fn read<D: Dim>(gpu: &GpuContext, matter: &Matter<D>) -> Vec<Grain> {
    matter.read(gpu).expect("read the particles")
}

/// A box with its lowest corner at 0, slippery walls, no gravity, and the longest steps.
pub fn quiet<D: Dim>(cell: f32, cells: [u32; 3], materials: Vec<Material>) -> MatterSettings<D> {
    MatterSettings {
        lower: D::vec(|_| 0.0),
        cell,
        cells: D::per_axis(|axis| cells[axis]),
        walls: D::per_axis(|_| Some([Contact::SLIPPERY; 2])),
        gravity: D::vec(|_| 0.0),
        time_step: MatterSettings::<D>::longest_time_step(&materials, cell),
        materials,
    }
}

/// A box of the first material at rest, with 2 particles for each cell along each axis.
pub fn piece<D: Dim>(lower: [f32; 3], upper: [f32; 3], cell: f32) -> Piece<D> {
    Piece {
        material: 0,
        lower: D::vec(|axis| lower[axis]),
        upper: D::vec(|axis| upper[axis]),
        spacing: 0.5 * cell,
        velocity: D::vec(|_| 0.0),
        jitter: 0.0,
    }
}

pub fn filled<D: Dim>(piece: &Piece<D>, inside: impl Fn(D::Vec) -> bool) -> Start<D> {
    let mut start = Start::default();
    start.fill(piece, &mut Rng::new(1, 0), inside);
    start
}

pub fn rubber(density: f32, stiffness: f32, squeeze: f32) -> Material {
    Material {
        density,
        law: Law::Elastic {
            stiffness,
            squeeze,
            breaks_at: f32::INFINITY,
        },
    }
}

/// The mean of something over particles.
pub fn mean(grains: &[Grain], of: impl Fn(&Grain) -> f64) -> f64 {
    grains.iter().map(of).sum::<f64>() / grains.len() as f64
}

/// Where a curve of times and values crosses 0.
fn crossings(curve: &[(f64, f64)]) -> Vec<f64> {
    curve
        .windows(2)
        .filter(|pair| (pair[0].1 > 0.0) != (pair[1].1 > 0.0))
        .map(|pair| {
            let [(t, a), (u, b)] = [pair[0], pair[1]];
            t + (u - t) * a / (a - b)
        })
        .collect()
}

/// A standing pressure wave.
#[derive(Debug)]
pub struct Wave {
    /// Its speed by the known one.
    pub speed: f64,
    /// How much of its height is left after two swings.
    pub left: f64,
}

/// A standing pressure wave with a length of 1 in a bar that fills the box, with steps that are
/// `part` as long as they may be.
pub fn wave<D: Dim>(gpu: &GpuContext, material: Material, cells: u32, part: f32) -> Wave {
    let cell = 1.0 / cells as f32;
    let mut settings = quiet::<D>(cell, [cells, 8, 8], vec![material]);
    settings.walls = D::per_axis(|_| None);
    settings.time_step *= part;
    let wide = 8.0 * cell;
    let start = filled(&piece::<D>([0.0; 3], [1.0, wide, wide], cell), |_| true);
    let mut matter = Matter::new(gpu, &settings, &start).expect("the settings make sense");
    let mut grains = read(gpu, &matter);
    // So weak that nothing yields.
    for grain in &mut grains {
        grain.velocity.x = 1.0e-3 * libm::sin(TAU * grain.place.x);
        grain.rate.x_axis.x = 1.0e-3 * TAU * libm::cos(TAU * grain.place.x);
    }
    matter.write(gpu, &grains);
    let shapes: Vec<f64> = grains.iter().map(|g| libm::sin(TAU * g.place.x)).collect();
    let speed = f64::from(material.wave_speed());
    let step = f64::from(settings.time_step);
    let every = (0.02 / speed / step).ceil() as u32;
    let mut curve = vec![];
    for i in 0..(2.3 / speed / step) as u32 / every {
        let grains = read(gpu, &matter);
        let sum: f64 = grains
            .iter()
            .zip(&shapes)
            .map(|(g, s)| g.velocity.x * s)
            .sum();
        curve.push((f64::from(i * every) * step, sum));
        run(gpu, &mut matter, every);
    }
    let zeros = crossings(&curve);
    let period = 2.0 * (zeros[zeros.len() - 1] - zeros[0]) / (zeros.len() - 1) as f64;
    let highest = curve
        .iter()
        .filter(|(time, _)| (time / period - 2.0).abs() < 0.2)
        .fold(0.0, |most: f64, (_, height)| most.max(height.abs()));
    Wave {
        speed: 1.0 / period / speed,
        left: highest / curve[0].1,
    }
}

/// How a bar swings that is held at one end.
#[derive(Debug)]
pub struct Swing {
    /// The period by the known one.
    pub period: f64,
    /// How far the end sags on average, by the known distance.
    pub sag: f64,
    /// The second swing by the first.
    pub left: f64,
}

/// A bar, six times as long as thick, that is held at one end and let go. In 3D it is as wide as
/// it is thick.
pub fn swing<D: Dim>(gpu: &GpuContext, across: u32) -> Swing {
    let (young, ratio, density, gravity) = (1.0e5_f32, 0.3_f32, 1000.0_f32, 0.1_f32);
    let (long, thick) = (0.3_f32, 0.05_f32);
    let cell = thick / across as f32;
    let held = 3.0 * thick;
    let cells = |width: f32| (width / cell).round() as u32;
    let deep = if D::AXES == 3 { 2.0 * thick } else { 0.0 };
    let mut settings = quiet::<D>(
        cell,
        [cells(held + long + 0.05), cells(0.25), cells(deep + thick)],
        vec![rubber(density, young, ratio)],
    );
    settings.gravity = D::vec(|axis| if axis == 1 { -gravity } else { 0.0 });
    let bar = piece::<D>(
        [held - 2.0 * thick, 0.1, thick],
        [held + long, 0.1 + thick, 2.0 * thick],
        cell,
    );
    let start = filled(&bar, |_| true);
    let mut matter = Matter::new(gpu, &settings, &start).expect("the settings make sense");
    let half = 0.5 * held;
    matter
        .set_obstacles(&[Obstacle::resting(
            Shape::Block {
                half: D::vec(|axis| [half, 2.0 * thick, 4.0 * thick][axis]),
            },
            D::vec(|axis| [half + 0.01 * cell, 0.1 + 0.5 * thick, 1.5 * thick][axis]),
            Contact::Stick,
        )])
        .expect("the clamp makes sense");
    let tip: Vec<usize> = (0..start.len())
        .filter(|i| start.positions[*i][0] > held + long - cell)
        .collect();
    // In 2D the bar can't get wider when it is squeezed, which makes it stiffer.
    let [young, ratio, density, gravity, long, thick] =
        [young, ratio, density, gravity, long, thick].map(f64::from);
    let modulus = if D::AXES == 2 {
        young / (1.0 - ratio * ratio)
    } else {
        young
    };
    let mass = density * thick;
    let bends = modulus * thick * thick * thick / 12.0;
    let slow = 3.516_015 / (long * long) * libm::sqrt(bends / mass);
    // Bending after Euler and Bernoulli, and shear after Timoshenko. The parts of the period add
    // up as squares by Dunkerley's rule, with a little more for the turning of the ends.
    let shears = 5.0 / 6.0 * young / (2.0 * (1.0 + ratio)) * thick;
    let sag = mass * gravity * long * long * (long * long / (8.0 * bends) + 0.5 / shears);
    let shaking = 0.25 * TAU / long * libm::sqrt(shears / mass);
    let turning = 4.65 * thick * thick / (12.0 * long * long);
    let known = TAU / slow * libm::sqrt(1.0 + slow * slow / (shaking * shaking) + turning);

    let step = f64::from(settings.time_step);
    let every = (known / 100.0 / step).ceil() as u32;
    let mut curve = vec![];
    for i in 0..(2.2 * known / step) as u32 / every {
        let grains = read(gpu, &matter);
        let height = tip.iter().map(|i| grains[*i].place.y).sum::<f64>() / tip.len() as f64;
        curve.push((f64::from(i * every) * step, height));
        run(gpu, &mut matter, every);
    }
    // The end turns where its speed crosses 0. Small fast swings on top don't count.
    let speeds: Vec<(f64, f64)> = curve
        .windows(9)
        .map(|w| (0.5 * (w[0].0 + w[8].0), w[8].1 - w[0].1))
        .collect();
    let mut turns = vec![0.0];
    for turn in crossings(&speeds) {
        if turn - turns[turns.len() - 1] > 0.3 * known {
            turns.push(turn);
        }
    }
    let at = |time: f64| {
        let i = (time / step / f64::from(every)).round() as usize;
        curve[i.min(curve.len() - 1)].1
    };
    let swings: Vec<f64> = turns
        .windows(2)
        .map(|pair| (at(pair[1]) - at(pair[0])).abs())
        .collect();
    Swing {
        period: 0.5 * turns[4] / known,
        sag: (at(0.0) - 0.5 * (at(turns[1]) + at(turns[2]))) / sag,
        left: swings[2] / swings[0],
    }
}

/// How a column of sand ends up.
#[derive(Debug)]
pub struct Heap {
    /// How much further it reaches than at the start, by its first radius.
    pub run_out: f64,
    /// Its height, by the first radius.
    pub height: f64,
    /// How densely its core is packed, by the column at the start.
    pub packing: f64,
    /// The slope of its middle part, in degrees.
    pub slope: f64,
}

/// A column of sand on a rough floor, `aspect` times as high as its radius, that has `cells` in
/// its radius. Walls without friction cut it through the middle: half of it in 2D, and a quarter
/// of the round column in 3D.
pub fn collapse<D: Dim>(gpu: &GpuContext, sand: Material, aspect: f32, cells: u32) -> Heap {
    let radius = 0.1_f32;
    let cell = radius / cells as f32;
    let high = aspect * radius;
    // Room for more than the longest run-out.
    let reach = if D::AXES == 2 { 2.3 } else { 1.7 };
    let far = radius * (1.6 + reach * f32::max(aspect, libm::powf(aspect, 2.0 / 3.0)));
    let far = far.min(radius * (2.6 + reach * libm::powf(aspect, 0.72)));
    let count = |width: f32| (width / cell).ceil() as u32;
    let mut settings = quiet::<D>(cell, [count(far), count(high) + 3, count(far)], vec![sand]);
    settings.gravity = D::vec(|axis| if axis == 1 { -9.81 } else { 0.0 });
    settings.walls = D::per_axis(|axis| {
        let floor = if axis == 1 {
            Contact::Stick
        } else {
            Contact::SLIPPERY
        };
        Some([floor, Contact::SLIPPERY])
    });
    let mut column = piece::<D>([0.0; 3], [radius, high, radius], cell);
    column.jitter = 0.5;
    let inside = |place: D::Vec| {
        let z = if D::AXES == 3 { place[2] } else { 0.0 };
        place[0] * place[0] + z * z < radius * radius
    };
    let start = filled(&column, inside);
    let mut matter = Matter::new(gpu, &settings, &start).expect("the settings make sense");
    let time = 6.0 * libm::sqrtf(high / 9.81) + 0.1;
    run(gpu, &mut matter, (time / settings.time_step) as u32);
    let grains = read(gpu, &matter);

    // The surface: the height of the matter in rings around the middle, one cell wide.
    let cell = f64::from(cell);
    let mut rings = vec![0.0; 2 * settings.cells[0] as usize];
    for grain in &grains {
        let ring = libm::hypot(grain.place.x, grain.place.z) / cell;
        rings[ring as usize] += grain.volume;
    }
    let heights: Vec<f64> = rings
        .iter()
        .enumerate()
        .map(|(i, volume)| {
            let i = i as f64;
            let ground = if D::AXES == 2 {
                cell
            } else {
                TAU / 8.0 * cell * cell * (2.0 * i + 1.0)
            };
            volume / ground
        })
        .collect();
    // It ends where less than half a cell is left, somewhere between the middles of two rings.
    let end = heights
        .iter()
        .position(|height| *height < 0.5 * cell)
        .expect("the box is wide enough");
    let part = (heights[end - 1] - 0.5 * cell) / (heights[end - 1] - heights[end]);
    let far = (end as f64 - 0.5 + part) * cell;
    let radius = f64::from(radius);
    // The highest particles are at the surface of the middle.
    let mut tops: Vec<f64> = grains
        .iter()
        .filter(|g| libm::hypot(g.place.x, g.place.z) < 2.0 * cell)
        .map(|g| g.place.y)
        .collect();
    tops.sort_by(f64::total_cmp);
    let top = tops[tops.len() * 49 / 50] + 0.25 * cell;
    // Well inside of it, away from the floor and the surface.
    let (wide, low, tall) = (0.5 * radius, 2.0 * cell, 0.6 * top);
    let core: f64 = grains
        .iter()
        .filter(|g| g.place.x < wide && g.place.z < wide && (low..tall).contains(&g.place.y))
        .map(|g| g.volume)
        .sum();
    let room = if D::AXES == 2 { wide } else { wide * wide } * (tall - low);
    let (a, b) = (end / 4, end * 3 / 4);
    let slope = (heights[a] - heights[b]) / ((b - a) as f64 * cell);
    Heap {
        run_out: far / radius - 1.0,
        height: top / radius,
        packing: core / room,
        slope: libm::atan(slope).to_degrees(),
    }
}

/// How a layer slides down a slope.
#[derive(Debug)]
pub struct Slide {
    /// How fast it gets faster, by gravity.
    pub gain: f64,
    /// The force of the floor along the slope by the one across it, as soon as it slides.
    pub drag: f64,
    /// How fast it is in the end, in metres per second.
    pub speed: f64,
}

/// A layer of matter, as many `cells` thick, on a floor that is tilted by some angle in degrees
/// and has no ends. It is watched for some `time` in seconds, after it had 0.1 s to sink a little
/// and to start to move.
pub fn slide<D: Dim>(
    gpu: &GpuContext,
    material: Material,
    floor: Contact,
    degrees: f32,
    cells: u32,
    time: f32,
) -> Slide {
    let cell = 0.1 / cells as f32;
    let mut settings = quiet::<D>(cell, [8, cells + 4, 8], vec![material]);
    let tilt = degrees.to_radians();
    settings.gravity =
        D::vec(|axis| [9.81 * libm::sinf(tilt), -9.81 * libm::cosf(tilt), 0.0][axis]);
    settings.walls = D::per_axis(|axis| (axis == 1).then_some([floor, Contact::SLIPPERY]));
    let layer = piece::<D>([0.0; 3], [8.0 * cell, 0.1, 8.0 * cell], cell);
    let start = filled(&layer, |_| true);
    let mut matter = Matter::new(gpu, &settings, &start).expect("the settings make sense");
    let speed = |matter: &Matter<D>| mean(&read(gpu, matter), |g| g.velocity.x);
    run(gpu, &mut matter, (0.1 / settings.time_step) as u32);
    let before = speed(&matter);
    let mut floor = [0.0; 2];
    let mut steps = 0;
    while steps as f32 * settings.time_step < time {
        run(gpu, &mut matter, 50);
        steps += 50;
        let [force, _] = matter.read_pushes(gpu).expect("read the pushes").walls[1];
        floor[0] += f64::from(force.x);
        floor[1] -= f64::from(force.y);
    }
    let time = f64::from(steps) * f64::from(settings.time_step);
    let speed = speed(&matter);
    Slide {
        gain: (speed - before) / time / 9.81,
        drag: floor[0] / floor[1],
        speed,
    }
}

/// Flow between two walls that it sticks to, pulled along by gravity.
#[derive(Debug)]
pub struct Channel {
    /// The largest difference from the known speeds, by the fastest of those.
    pub off: f64,
    /// The speed of the middle by the known one, or how far it moved in metres if it is known to
    /// rest.
    pub middle: f64,
}

/// Mud in a channel, `cells` wide, and gravity `pull` times as strong as it needs to start moving.
pub fn channel<D: Dim>(gpu: &GpuContext, exponent: f32, cells: u32, pull: f32) -> Channel {
    let (density, yields_at, thickness, half) = (1500.0_f32, 50.0_f32, 20.0_f32, 0.05_f32);
    let cell = 2.0 * half / cells as f32;
    let mud = Material {
        density,
        law: Law::Mud {
            stiffness: 1.0e5,
            squeeze: 0.3,
            yields_at,
            thickness,
            exponent,
        },
    };
    let mut settings = quiet::<D>(cell, [8, cells, 8], vec![mud]);
    let gravity = pull * yields_at / (density * half);
    settings.gravity = D::vec(|axis| if axis == 0 { gravity } else { 0.0 });
    settings.walls = D::per_axis(|axis| (axis == 1).then_some([Contact::Stick; 2]));
    let wide = 8.0 * cell;
    let start = filled(
        &piece::<D>([0.0; 3], [wide, 2.0 * half, wide], cell),
        |_| true,
    );
    let mut matter = Matter::new(gpu, &settings, &start).expect("the settings make sense");
    let [density, yields_at, thickness, half, gravity, n] =
        [density, yields_at, thickness, half, gravity, exponent].map(f64::from);
    // Speeds even out over the channel in about this time.
    let time = 3.0 * density * half * half / thickness;
    run(
        gpu,
        &mut matter,
        (time / f64::from(settings.time_step)) as u32,
    );
    let weight = density * gravity;
    let plug = yields_at / weight;
    let known = |from_middle: f64| {
        let power = (n + 1.0) / n;
        let part = |y: f64| libm::pow((y - plug).max(0.0), power);
        n / (n + 1.0) * libm::pow(weight / thickness, 1.0 / n) * (part(half) - part(from_middle))
    };
    let grains = read(gpu, &matter);
    let far = |g: &Grain| (g.place.y - half).abs();
    let mut core = grains.clone();
    core.retain(|g| far(g) < 0.1 * half);
    let middle = mean(&core, |g| g.velocity.x);
    let fastest = known(0.0);
    if plug >= half {
        // Its speed would only tell how it swings.
        let wide = f64::from(wide);
        let far = grains.iter().zip(&start.positions).map(|(g, first)| {
            let way = (g.place.x - f64::from(first[0])).abs();
            way.min(wide - way)
        });
        return Channel {
            off: 0.0,
            middle: far.fold(0.0, f64::max),
        };
    }
    let off = grains
        .iter()
        .map(|g| (g.velocity.x - known(far(g))).abs())
        .fold(0.0, f64::max);
    Channel {
        off: off / fastest,
        middle: middle / fastest,
    }
}

/// Mass, momentum, angular momentum about the origin, and energy of motion.
pub fn totals(
    settings_cell: f32,
    materials: &[Material],
    grains: &[Grain],
) -> (f64, DVec3, DVec3, f64) {
    let spread = f64::from(settings_cell * settings_cell) / 4.0;
    let mut sums = (0.0, DVec3::ZERO, DVec3::ZERO, 0.0);
    for g in grains {
        let mass = f64::from(materials[g.material].density) * g.volume;
        let turning = DVec3::new(
            g.rate.y_axis.z - g.rate.z_axis.y,
            g.rate.z_axis.x - g.rate.x_axis.z,
            g.rate.x_axis.y - g.rate.y_axis.x,
        );
        let square: f64 = g.rate.to_cols_array().iter().map(|v| v * v).sum();
        sums.0 += mass;
        sums.1 += g.velocity * mass;
        sums.2 += (g.place.cross(g.velocity) + turning * spread) * mass;
        sums.3 += 0.5 * mass * (g.velocity.length_squared() + spread * square);
    }
    sums
}
