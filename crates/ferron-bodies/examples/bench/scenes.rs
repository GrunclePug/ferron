use std::sync::Arc;
use std::time::Instant;

use ferron_gpu::GpuContext;

use super::*;

/// Steps until things lie on each other.
const SETTLE: usize = 120;
const SAMPLES: usize = 21;

fn thing(world: &mut PhysicsWorld, place: [f32; 3], shape: ColliderBuilder) -> RigidBodyHandle {
    // Things that sleep cost nothing.
    let body = RigidBodyBuilder::dynamic()
        .translation(at(place))
        .can_sleep(false);
    world.insert(body, shape).0
}

/// How many fit side by side for a heap that is about as high as it is wide.
fn across(count: usize) -> usize {
    (1..)
        .find(|n: &usize| n.pow(AXES as u32) >= count)
        .expect("there are enough numbers")
}

/// Call `add` with `count` places that are `apart`, inside of walls.
fn heap(
    world: &mut PhysicsWorld,
    count: usize,
    apart: f32,
    mut add: impl FnMut(&mut PhysicsWorld, usize, [f32; 3]),
) {
    let across = across(count);
    let layer = across.pow(AXES as u32 - 1);
    let half = across as f32 * apart / 2.0;
    for side in [-1.0, 1.0] {
        let wide = half + 1.0;
        let wall = cuboid([0.5, 1000.0, wide]).translation(at([side * (half + 0.5), 0.0, 0.0]));
        world.insert_collider(wall, None);
        if AXES == 3 {
            let wall = cuboid([wide, 1000.0, 0.5]).translation(at([0.0, 0.0, side * (half + 0.5)]));
            world.insert_collider(wall, None);
        }
    }
    for i in 0..count {
        let place =
            [i % layer % across, i / layer, i % layer / across].map(|n| (n as f32 + 0.5) * apart);
        // Every other layer is a little to the side, so that nothing balances.
        let shift = if (i / layer).is_multiple_of(2) {
            0.05
        } else {
            -0.05
        } * apart;
        let place = [place[0] - half + shift, place[1], place[2] - half + shift];
        add(world, i, place);
    }
}

/// Boxes in rows, each with one less than the row below.
fn pyramid(world: &mut PhysicsWorld, count: usize) {
    let rows = (1..)
        .find(|n| n * (n + 1) / 2 >= count)
        .expect("there are enough numbers");
    for row in 0..rows {
        for i in 0..rows - row {
            let x = i as f32 * 1.02 + row as f32 * 0.51;
            thing(world, [x, 0.5 + row as f32, 0.0], cuboid([0.5; 3]));
        }
    }
}

/// Boxes, balls and capsules.
fn pile(world: &mut PhysicsWorld, count: usize) {
    heap(world, count, 1.1, |world, i, place| {
        let shape = match i % 3 {
            0 => cuboid([0.4; 3]),
            1 => ColliderBuilder::ball(0.45),
            _ => ColliderBuilder::capsule_y(0.25, 0.25),
        };
        thing(world, place, shape);
    });
}

/// Chains of ten links each.
fn chains(world: &mut PhysicsWorld, count: usize) {
    heap(world, count / 10, 3.0, |world, _, place| {
        let mut last = None;
        for i in 0..10_u8 {
            let link = ColliderBuilder::capsule_x(0.09, 0.05);
            let [x, y, z] = place;
            let body = thing(world, [x + f32::from(i) * 0.28 - 1.3, y, z], link);
            if let Some(last) = last {
                let joint = hinge()
                    .local_anchor1(at([0.14, 0.0, 0.0]))
                    .local_anchor2(at([-0.14, 0.0, 0.0]));
                world.insert_impulse_joint(last, body, joint);
            }
            last = Some(body);
        }
    });
}

/// Blocks of jelly.
fn soft(world: &mut PhysicsWorld, count: usize) {
    heap(world, count, 1.3, |world, _, place| {
        world.insert_soft_body(jelly(at(place)));
    });
}

fn start(build: Build, count: usize) -> PhysicsWorld {
    let mut world = PhysicsWorld::new();
    world.gravity = at([0.0, -9.81, 0.0]);
    let floor = cuboid([1000.0, 1.0, 1000.0]).translation(at([0.0, -1.0, 0.0]));
    world.insert_collider(floor, None);
    build(&mut world, count);
    world
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[SAMPLES / 2]
}

/// Median milliseconds for one step, once everything has fallen down. The world goes on the same
/// way with any number of threads, so they take turns.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn time(build: Build, count: usize, threads: &[usize]) -> Vec<f64> {
    let mut world = start(build, count);
    let mut pools = vec![];
    for &threads in threads {
        world.configure_thread_pool(threads).expect("start threads");
        pools.push((world.thread_pool(), vec![]));
    }
    for _ in 0..SETTLE {
        step(&mut world);
    }
    for _ in 0..SAMPLES {
        for (pool, samples) in &mut pools {
            world.set_thread_pool(pool.clone());
            // The threads wake up and get the world into their caches.
            step(&mut world);
            let start = Instant::now();
            step(&mut world);
            samples.push(start.elapsed().as_secs_f64() * 1000.0);
        }
    }
    let samples = pools.into_iter().map(|(_, samples)| samples);
    samples.map(median).collect()
}

/// The same on the GPU, until it is done with the step.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn time_on_gpu(gpu: &GpuContext, programs: &Arc<Programs>, build: Build, count: usize) -> f64 {
    let mut world = start(build, count);
    let room = Room::for_pile(&world);
    let bodies = GpuBodies::new(gpu, programs, &world, room);
    let mut bodies = bodies.expect("the GPU can do all of it");
    for _ in 0..SETTLE {
        bodies.step(gpu).expect("submit a step");
    }
    gpu.wait_idle().expect("the GPU works");
    let samples = (0..SAMPLES).map(|_| {
        let start = Instant::now();
        bodies.step(gpu).expect("submit a step");
        gpu.wait_idle().expect("the GPU works");
        start.elapsed().as_secs_f64() * 1000.0
    });
    let median = median(samples.collect());
    bodies.read_back(gpu, &mut world).expect("enough room");
    median
}

type Build = fn(&mut PhysicsWorld, usize);

pub fn measure_all(threads: &[usize]) {
    let scenes: [(&str, Build, &[usize]); 4] = [
        ("Pyramid", pyramid, &[1_035, 10_011]),
        ("Pile", pile, &[1_000, 10_000]),
        ("Chains", chains, &[1_000, 10_000]),
        ("Jelly", soft, &[10, 100]),
    ];
    for (name, build, counts) in scenes {
        for &count in counts {
            print!("| {name} | {AXES}D | {count} |");
            for milliseconds in time(build, count, threads) {
                print!(" {milliseconds:.2} |");
            }
            println!();
        }
    }
}

/// Rapier against Nexus.
pub fn compare(gpu: &GpuContext, threads: usize) {
    let scenes: [(&str, Build, &[usize]); 2] = [
        ("Pyramid", pyramid, &[1_035, 10_011, 50_086]),
        ("Pile", pile, &[1_000, 10_000, 50_000]),
    ];
    let programs = Arc::new(Programs::new(gpu).expect("the shaders compile"));
    for (name, build, counts) in scenes {
        for &count in counts {
            let rapier = time(build, count, &[threads])[0];
            let nexus = time_on_gpu(gpu, &programs, build, count);
            println!("| {name} | {AXES}D | {count} | {rapier:.2} | {nexus:.2} |");
        }
    }
}
