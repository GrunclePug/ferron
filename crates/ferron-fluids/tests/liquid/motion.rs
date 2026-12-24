//! What has to stay the same whatever a liquid does.

use ferron_core::Rng;
use ferron_fluids::liquid::{Fill, LiquidSettings, Pressure, Solid, Substance};
use ferron_fluids::{D2, D3, Dim};
use ferron_gpu::read_buffer;

use crate::common::{PLAIN, Particle, Run, energy};
use crate::tension::row;

/// The sum of the velocities, and that of how much they turn around the origin.
fn momentum(state: &[Particle], density: impl Fn(&Particle) -> f64) -> ([f64; 3], [f64; 3]) {
    let (mut straight, mut turning) = ([0.0; 3], [0.0; 3]);
    for particle in state {
        let ([x, y, z], [u, v, w]) = (particle.position, particle.velocity);
        let mass = density(particle);
        for (sum, part) in straight.iter_mut().zip([u, v, w]) {
            *sum += mass * part;
        }
        for (sum, part) in turning
            .iter_mut()
            .zip([y * w - z * v, z * u - x * w, x * v - y * u])
        {
            *sum += mass * part;
        }
    }
    (straight, turning)
}

/// Two drops of different liquids that hit each other off centre, far from anything else.
fn collision<D: Dim>(pressure: Pressure) -> (LiquidSettings<D>, Fill<D>) {
    let spacing = 0.002;
    let radius = 0.012;
    let corner = D::vec(|_| -0.04);
    let space = D::vec(|_| 0.08);
    let mut settings = LiquidSettings::<D>::new(
        corner,
        space,
        spacing,
        vec![Substance::WATER, Substance::OIL],
    );
    settings.gravity = D::vec(|_| 0.0);
    settings.time_step = settings.good_time_step(1.0);
    settings.pressure = pressure;
    let mut fill = Fill::<D>::default();
    let side = |sign: f32| D::vec(|axis| [0.015, 0.004, 0.002][axis] * sign);
    fill.ball(spacing, side(-1.0), radius, 0);
    let first = fill.len();
    fill.ball(spacing, side(1.0), radius, 1);
    fill.moving(0, D::vec(|axis| if axis == 0 { 0.5 } else { 0.0 }));
    fill.moving(first, D::vec(|axis| if axis == 0 { -0.7 } else { 0.1 }));
    // Out of the pattern, so that no errors cancel out.
    let mut rng = Rng::new(3, 0);
    for place in &mut fill.positions {
        *place = *place + D::vec(|_| (rng.next_f32() - 0.5) * 0.2 * spacing);
    }
    (settings, fill)
}

fn keeps_momentum<D: Dim>() {
    let (settings, fill) = collision::<D>(Pressure::DivergenceFree {
        tolerance: 1e-4,
        most: 30,
    });
    let liquids = settings.liquids.clone();
    let density = |p: &Particle| f64::from(liquids[p.kind as usize].density);
    let mut run = Run::new(settings, &fill, &[]);
    let before = run.state();
    let (start, start_turn) = momentum(&before, density);
    // The momentum of each drop is the scale for errors.
    let scale: f64 = before
        .iter()
        .map(|p| density(p) * p.velocity[0].abs())
        .sum();
    run.pass(0.03);
    let after = run.state();
    let (end, end_turn) = momentum(&after, density);
    let off = |a: [f64; 3], b: [f64; 3]| {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    };
    let straight = off(start, end) / scale;
    let turning = off(start_turn, end_turn) / (scale * 0.012);
    let lost = 1.0 - energy(&after) / energy(&before);
    println!(
        "{}D: momentum off by {straight:.1e}, turning by {turning:.1e}, {:.0}% of the energy lost",
        D::AXES,
        100.0 * lost
    );
    assert!(straight < 1e-5, "{straight}");
    assert!(turning < 5e-3, "{turning}");
    assert!((0.0..0.9).contains(&lost), "{lost}");
}

#[test]
fn drops_that_collide_keep_their_momentum() {
    keeps_momentum::<D2>();
    keeps_momentum::<D3>();
}

fn bits(state: &[Particle]) -> Vec<u64> {
    state
        .iter()
        .flat_map(|p| p.position.iter().chain(&p.velocity).chain([&p.pressure]))
        .map(|x| x.to_bits())
        .collect()
}

/// The same start gives the same bits, however the steps are divided into submissions.
#[test]
fn every_run_is_the_same() {
    for pressure in [
        Pressure::DivergenceFree {
            tolerance: 1e-4,
            most: 10,
        },
        Pressure::PositionBased { rounds: 3 },
    ] {
        let (settings, fill) = collision::<D3>(pressure);
        let corner = settings.lower;
        let tank = Solid::tank(corner, settings.size, settings.spacing);
        let runs = [&[20][..], &[20], &[7, 1, 12]].map(|parts| {
            let mut run = Run::new(settings.clone(), &fill, std::slice::from_ref(&tank));
            for steps in parts {
                run.step(*steps);
            }
            bits(&run.state())
        });
        assert!(
            runs[0] == runs[1],
            "{pressure:?}: a second run is different"
        );
        assert!(runs[0] == runs[2], "{pressure:?}: submissions matter");
    }
}

/// Run a liquid for a while, and then do the next step over and over. Returns how often the result
/// had other bits than the first time.
fn replay<D: Dim>(settings: LiquidSettings<D>, fill: &Fill<D>, solids: &[Solid<D>]) -> usize {
    const AT_ONCE: u64 = 20;
    let mut run = Run::new(settings, fill, solids);
    run.step(60);
    let gpu = &run.gpu;
    let buffer = |size: u64| {
        gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("replay"),
            size,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };
    let state = [
        run.liquid.positions(),
        run.liquid.velocities(),
        run.liquid.pressures(),
        run.liquid.labels(),
    ]
    .map(wgpu::Buffer::clone);
    let start = state.each_ref().map(|part| buffer(part.size()));
    let size: u64 = state.iter().map(wgpu::Buffer::size).sum();
    let results = buffer(AT_ONCE * size);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for (part, copy) in state.iter().zip(&start) {
        encoder.copy_buffer_to_buffer(part, 0, copy, 0, part.size());
    }
    gpu.queue.submit(Some(encoder.finish()));

    let mut first: Option<Vec<u32>> = None;
    let mut others = 0;
    for _ in 0..100 {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let mut at = 0;
        for _ in 0..AT_ONCE {
            for (part, copy) in state.iter().zip(&start) {
                encoder.copy_buffer_to_buffer(copy, 0, part, 0, part.size());
            }
            run.liquid.encode(gpu, &mut encoder, 1);
            for part in &state {
                encoder.copy_buffer_to_buffer(part, 0, &results, at, part.size());
                at += part.size();
            }
        }
        gpu.queue.submit(Some(encoder.finish()));
        let words = (AT_ONCE * size / 4) as usize;
        let results: Vec<u32> = read_buffer(gpu, &results, words).expect("it can be read");
        for result in results.chunks((size / 4) as usize) {
            let first = first.get_or_insert_with(|| result.to_vec());
            others += usize::from(result != first);
        }
    }
    others
}

/// The scenes of the test below by their number.
fn replay_scene<D: Dim>(number: usize) -> usize {
    let exact = Pressure::DivergenceFree {
        tolerance: 1e-4,
        most: 30,
    };
    let liquid = match number {
        0 => {
            let (settings, fill) = collision::<D>(exact);
            return replay(settings, &fill, &[]);
        }
        1 => {
            let (settings, fill) = collision::<D>(Pressure::PositionBased { rounds: 3 });
            return replay(settings, &fill, &[]);
        }
        2 => {
            let (across, drops) = if D::AXES == 2 { (24, 8) } else { (12, 2) };
            let (settings, fill) = row::<D>(across, drops);
            return replay(settings, &fill, &[]);
        }
        3 => PLAIN,
        4 => Substance::WATER,
        _ => Substance::HONEY,
    };
    let spacing = if D::AXES == 2 { 0.005 } else { 0.02 };
    let corner = D::vec(|_| 0.0);
    let size = D::vec(|_| 0.6);
    let settings = LiquidSettings::<D>::new(corner, size, spacing, vec![liquid]);
    let mut fill = Fill::<D>::default();
    fill.block(spacing, corner, D::vec(|axis| [0.3, 0.4, 0.6][axis]), 0);
    replay(settings, &fill, &[Solid::tank(corner, size, spacing)])
}

/// NVIDIA's driver can have two programs for the same shader, which don't round in the same places,
/// and change between them while a liquid runs. We only saw it while other programs kept the card
/// busy, too, so this runs a few scenes at the same time. The shaders use `fma` where it did
/// happen.
#[test]
#[ignore = "takes a while, and is for a graphics card: FERRON_HARDWARE=1"]
fn a_step_is_the_same_every_time() {
    fn all<D: Dim>() -> usize {
        std::thread::scope(|scope| {
            let runs =
                [0, 1, 2, 3, 4, 5].map(|number| scope.spawn(move || replay_scene::<D>(number)));
            let others = runs.map(|run| run.join().expect("it runs"));
            println!("{}D: {others:?} of 2000 steps are different", D::AXES);
            others.iter().sum()
        })
    }
    assert_eq!(all::<D2>() + all::<D3>(), 0);
}
