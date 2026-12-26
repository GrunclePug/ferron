//! A world that changes against one that was so from the beginning.

use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::{
    Bands, Effort, Eye, Live, Matter, Mesh, Picture, Pictures, Reference, Sky, Stage, Thing, Way,
    World,
};
use glam::{Affine3A, Vec2, Vec3};

const SIZE: [u32; 2] = [96, 64];

fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

fn at(x: f32, y: f32, z: f32) -> Affine3A {
    Affine3A::from_translation(Vec3::new(x, y, z))
}

fn eye() -> Eye {
    Eye::towards(Vec3::new(0.0, 1.5, 5.0), Vec3::new(0.0, 0.5, 0.0))
}

fn update(gpu: &GpuContext, stage: &mut Stage, world: &mut World) {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    stage
        .update(gpu, &mut encoder, world)
        .expect("there is enough room");
    gpu.queue.submit(Some(encoder.finish()));
}

fn exact(gpu: &GpuContext, stage: &Stage) -> Vec<Bands> {
    let mut picture = Reference::new(gpu, stage, SIZE, eye(), 1).expect("it fits");
    picture.run(gpu, stage, 8).expect("the device works");
    picture.read(gpu).expect("the device works")
}

fn floor(world: &mut World) {
    world
        .add(
            Mesh::floor(Vec2::splat(12.0), 1.0),
            Matter::matte(Bands([0.5; 4])),
            Affine3A::IDENTITY,
        )
        .expect("it is fine");
    world.set_sky(Sky::even(Bands([10.0; 4])));
}

/// A ball that was made longer, and shines.
fn long(points: &[Vec3]) -> Vec<Vec3> {
    points
        .iter()
        .map(|p| *p * Vec3::new(1.0, 1.8, 0.7) + Vec3::new(0.0, 0.2, 0.0))
        .collect()
}

#[test]
fn a_shape_that_was_bent_looks_like_one_that_began_so() {
    let gpu = gpu();
    for light in [0.0, 200.0] {
        let matter = Matter {
            glow: Bands([light; 4]),
            ..Matter::glossy(Bands([0.4, 0.3, 0.6, 0.5]), 0.4)
        };
        let mut ball = Mesh::ball(0.5, 24);
        let place = at(0.3, 0.9, 0.0);

        let mut world = World::new();
        floor(&mut world);
        let thing = world.add(ball.clone(), matter, place).expect("it is fine");
        let mesh = world.thing(thing).expect("it is there").mesh;
        let mut stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
        // More than once, because old and new corners take turns.
        for part in [0.2, 1.4, 1.0] {
            let points: Vec<Vec3> = long(&ball.points).iter().map(|p| *p * part).collect();
            world.bend(mesh, &points, &[], &[]).expect("it is finite");
            update(&gpu, &mut stage, &mut world);
        }
        // Until the lamp counts as one that rests.
        for _ in 0..40 {
            update(&gpu, &mut stage, &mut world);
        }
        let bent = exact(&gpu, &stage);

        ball.points = long(&ball.points);
        let mut world = World::new();
        floor(&mut world);
        world.add(ball.smooth(), matter, place).expect("it is fine");
        let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
        let made = exact(&gpu, &stage);
        let other = bent.iter().zip(&made).filter(|(a, b)| a != b).count();
        // A ray through the edge of a triangle can go either way.
        assert!(
            other < 20,
            "{other} pixels are different with light {light}"
        );
    }
    let mut world = World::new();
    let ball = world.add_mesh(Mesh::ball(1.0, 8)).expect("it is fine");
    assert!(world.bend(ball, &[Vec3::ZERO], &[], &[]).is_err());
}

#[test]
fn what_comes_later_looks_as_if_it_had_been_there() {
    let gpu = gpu();
    // Each picture has its own colours, and two of them have other sizes.
    let picture = |number: u32| {
        Picture::from_fn([200 + 300 * (number % 3); 2], |x, y| {
            let stripes = libm::sinf((x + y) * 40.0 + number as f32) * 100.0 + 128.0;
            [stripes as u8, (number * 40) as u8, (x * 255.0) as u8, 255]
        })
    };
    let add = |world: &mut World, number: u32| {
        let colour = world.add_picture(picture(number)).expect("it is fine");
        let matter = world.add_matter(Matter {
            pictures: Pictures {
                colour: Some(colour),
                ..Pictures::default()
            },
            glow: Bands([if number == 4 { 30.0 } else { 0.0 }; 4]),
            ..Matter::matte(Bands::ALL)
        });
        let mesh = world
            .add_mesh(Mesh::block(Vec3::splat(0.6), 0.5 + 0.1 * number as f32))
            .expect("it is fine");
        // Many of them, so that there has to be more room.
        for i in 0..6 {
            world.add_thing(Thing {
                mesh,
                matter,
                place: at(number as f32 - 2.5, 0.3 + 0.7 * i as f32, -0.2 * i as f32),
            });
        }
    };
    let mut world = World::new();
    floor(&mut world);
    let mut stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    for number in 0..6 {
        add(&mut world, number);
        update(&gpu, &mut stage, &mut world);
    }
    for _ in 0..40 {
        update(&gpu, &mut stage, &mut world);
    }
    let later = exact(&gpu, &stage);

    let mut world = World::new();
    floor(&mut world);
    (0..6).for_each(|number| add(&mut world, number));
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    let once = exact(&gpu, &stage);
    let other = later.iter().zip(&once).filter(|(a, b)| a != b).count();
    assert!(other < 20, "{other} pixels are different");
}

/// A shape whose corners move looks like a thing that moves, also to what makes pictures clear.
#[test]
fn bending_has_a_motion() {
    let gpu = gpu();
    let far = Vec3::new(0.25, 0.1, 0.0);
    let ball = Mesh::ball(0.8, 24);
    let motion = |bends: bool| {
        let mut world = World::new();
        floor(&mut world);
        let place = at(0.0, 1.0, 0.0);
        let thing = world
            .add(ball.clone(), Matter::default(), place)
            .expect("it is fine");
        let mut stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
        let effort = Effort {
            photons: 1 << 10,
            cells: 1 << 12,
            ..Effort::default()
        };
        let mut live = Live::new(&gpu, &stage, SIZE, effort).expect("it fits");
        let mut pictures = vec![];
        for i in 0..3 {
            let by = far * (i + 1).min(2) as f32;
            if bends {
                let mesh = world.thing(thing).expect("it is there").mesh;
                let points: Vec<Vec3> = ball.points.iter().map(|p| *p + by).collect();
                if i < 2 {
                    world
                        .bend(mesh, &points, &ball.normals, &[])
                        .expect("it is finite");
                }
            } else {
                world.move_thing(thing, Affine3A::from_translation(by) * place);
            }
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            stage
                .update(&gpu, &mut encoder, &mut world)
                .expect("there is enough room");
            live.encode(&gpu, &mut encoder, &stage, eye(), [0.5; 2], 1.0)
                .expect("the device takes it");
            gpu.queue.submit(Some(encoder.finish()));
            pictures.push(read_float_texture(&gpu, live.motion()).expect("the device works"));
        }
        pictures
    };
    let (moved, bent) = (motion(false), motion(true));
    for (picture, (a, b)) in moved.iter().zip(&bent).enumerate() {
        let furthest = a
            .iter()
            .zip(b)
            .flat_map(|(a, b)| (0..4).map(move |i| (a[i] - b[i]).abs() / (1.0 + a[i].abs())))
            .fold(0.0, f32::max);
        assert!(furthest < 0.01, "picture {picture}: {furthest}");
        let fastest = a.iter().map(|m| m[0].abs()).fold(0.0, f32::max);
        if picture < 2 {
            assert!(fastest > 1.0, "picture {picture}: only {fastest} pixels");
        } else {
            assert!(fastest < 0.01, "it rests, but moves by {fastest} pixels");
        }
    }
}
