//! A world that changes against one that was so from the beginning.

use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::{
    Bands, Effort, Eye, Live, Matter, Mesh, Metal, Picture, Pictures, Reference, Sky, Stage, Thing,
    Way, World,
};
use glam::{Affine3A, DMat2, DVec2, DVec3, Vec2, Vec3};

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

/// What a pane or a mirror shows moves on the picture as if it were behind that, as far away as it is before it, also if it
/// or the pane moves. What makes pictures clear smears it otherwise.
#[test]
fn what_is_mirrored_has_its_own_motion() {
    let gpu = gpu();
    let glass = Matter {
        thin: true,
        ..Matter::glass()
    };
    let silver = Matter::metal(Metal::Silver, 0.0);
    let effort = Effort {
        photons: 1 << 10,
        cells: 1 << 12,
        ..Effort::default()
    };
    // Once in the pane, and once without one and where it seems to be. Looks for lamps go back from a pane in every pixel,
    // and others only now and then.
    let motion = |pane: Option<Matter>, glows: bool| {
        let bright = Matter::glowing(Bands::of_srgb([255; 3]), 100.0);
        let shown = if glows { bright } else { Matter::default() };
        let mut world = World::new();
        let mut add = |mesh: Mesh, matter: Matter| {
            let thing = world.add(mesh, matter, Affine3A::IDENTITY);
            thing.expect("it is fine")
        };
        let wall = add(Mesh::block(Vec3::new(40.0, 40.0, 0.2), 1.0), shown);
        let block = add(Mesh::block(Vec3::splat(0.8), 1.0), shown);
        // Nobody sees this one.
        let lamp = add(Mesh::ball(1.0, 16), bright);
        let things = pane.map(|matter| {
            // Something to see behind it, which has another motion.
            let black = Matter::matte(Bands::NONE);
            (
                add(Mesh::wall(Vec2::splat(8.0), 1.0), black),
                add(Mesh::wall(Vec2::splat(8.0), 1.0), matter),
            )
        });
        let places = |world: &mut World, step: f32| {
            let pane_at = 0.01 * step;
            let mut show = |thing, x: f32, y: f32, z: f32| {
                let z = if pane.is_some() { z } else { 2.0 * pane_at - z };
                world.move_thing(thing, at(x, y, z));
            };
            show(wall, 0.0, 0.0, 6.0);
            show(lamp, 0.0, 9.0, 3.0);
            show(block, 0.3 + 0.05 * step, 0.2, 3.0 - 0.1 * step);
            if let Some((behind, pane)) = things {
                show(behind, 0.0, 0.0, -1.0);
                show(pane, 0.0, 0.0, pane_at);
            }
        };
        places(&mut world, 0.0);
        let mut stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
        let mut live = Live::new(&gpu, &stage, SIZE, effort).expect("it fits");
        let mut last = vec![];
        for i in 0..3 {
            let step = i as f32;
            places(&mut world, step);
            let from = Vec3::new(-0.8 + 0.06 * step, 0.3 + 0.02 * step, 1.5 - 0.05 * step);
            let eye = Eye {
                fov: 1.0,
                ..Eye::towards(from, Vec3::ZERO)
            };
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            stage
                .update(&gpu, &mut encoder, &mut world)
                .expect("there is enough room");
            live.encode(&gpu, &mut encoder, &stage, eye, [0.5; 2], 1.0)
                .expect("the device takes it");
            gpu.queue.submit(Some(encoder.finish()));
            let shown = match pane {
                Some(matter) if matter.metal == 0.0 => live.mirrored_motion(),
                _ => live.motion(),
            };
            last = read_float_texture(&gpu, shown).expect("the device works");
        }
        last
    };
    let there = motion(None, true);
    let steps = there.iter().map(|m| m[0].abs());
    let [least, most] = [f32::min, f32::max].map(|pick| steps.clone().reduce(pick).unwrap_or(0.0));
    println!("they move by {least} to {most} pixels");
    assert!(most > least + 1.0, "all of it moves alike");
    // At the edges of the block, rounding decides which one a ray meets. And what only some looks find is as in the pixels
    // around there.
    for (name, pane, glows, far_off, most) in [
        ("lamps in glass", glass, true, 0.02, 0.005),
        ("others in glass", glass, false, 0.2, 0.1),
        ("all in silver", silver, false, 0.02, 0.005),
    ] {
        let mirrored = motion(Some(pane), glows);
        let off = mirrored.iter().zip(&there).filter(|(a, b)| {
            let [x, y] = [0, 1].map(|i| (a[i] - b[i]).abs());
            x.max(y) > far_off
        });
        let part = off.count() as f32 / there.len() as f32;
        println!("{name}: {part} are off");
        if pane.metal == 0.0 {
            // What is behind the pane is black.
            let all = mirrored.iter().map(|m| m[2]).sum::<f32>() / there.len() as f32;
            assert!(
                (all - 1.0).abs() < 1e-3,
                "{name}: {all} of the light is mirrored"
            );
        }
        assert!(part < most, "{name}: {part} of the pixels are off");
    }
}

/// A round mirror shows things as if they were nearer than in a flat one, so they move another way.
#[test]
fn what_a_round_mirror_shows_moves_as_if_it_were_nearer() {
    const FAR: f64 = 3.9;
    let gpu = gpu();
    let mut world = World::new();
    let wall = Mesh::block(Vec3::new(60.0, 60.0, 0.2), 1.0);
    for (mesh, matter, z) in [
        (wall, Matter::default(), FAR as f32 + 0.1),
        (Mesh::ball(1.0, 256), Matter::metal(Metal::Silver, 0.0), 0.0),
    ] {
        world
            .add(mesh, matter, at(0.0, 0.0, z))
            .expect("it is fine");
    }
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    let effort = Effort {
        photons: 1 << 10,
        cells: 1 << 12,
        ..Effort::default()
    };
    let mut live = Live::new(&gpu, &stage, SIZE, effort).expect("it fits");
    let eyes = [0.0, 1.0].map(|step: f32| Eye {
        fov: 0.5,
        ..Eye::towards(Vec3::new(0.1 * step, 0.04 * step, 2.5), Vec3::ZERO)
    });
    for eye in eyes {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        live.encode(&gpu, &mut encoder, &stage, eye, [0.5; 2], 1.0)
            .expect("the device takes it");
        gpu.queue.submit(Some(encoder.finish()));
    }
    let motion = read_float_texture(&gpu, live.motion()).expect("the device works");
    // The place on the wall that a ray through this place of the picture meets, by way of the ball.
    let shown = |eye: &Eye, pixel: DVec2| {
        let size = SIZE.map(f64::from);
        let from = eye.at.as_dvec3();
        let ahead = eye.ahead.as_dvec3().normalize();
        let right = ahead.cross(DVec3::Y).normalize();
        let half = libm::tan(f64::from(eye.fov) / 2.0);
        let on = [2.0 * pixel.x / size[0] - 1.0, 1.0 - 2.0 * pixel.y / size[1]];
        let along = (ahead
            + half * (on[0] * size[0] / size[1] * right + on[1] * right.cross(ahead)))
        .normalize();
        let b = from.dot(along);
        let normal = from + (-b - (b * b - from.length_squared() + 1.0).sqrt()) * along;
        let back = along - 2.0 * along.dot(normal) * normal;
        (normal + (FAR - normal.z) / back.z * back).truncate()
    };
    let [mut off, mut all] = [0.0; 2];
    for (i, moved) in motion.iter().enumerate() {
        let number = [i as u32 % SIZE[0], i as u32 / SIZE[0]];
        let pixel = DVec2::from(number.map(f64::from)) + 0.5;
        // At its edge, all of the room is in a few pixels.
        if pixel.distance(DVec2::from(SIZE.map(f64::from)) / 2.0) > f64::from(SIZE[1]) / 2.0 {
            continue;
        }
        let want = shown(&eyes[1], pixel);
        let mut before = pixel;
        for _ in 0..20 {
            const STEP: f64 = 1e-3;
            let here = shown(&eyes[0], before);
            let [x, y] =
                [DVec2::X, DVec2::Y].map(|to| (shown(&eyes[0], before + STEP * to) - here) / STEP);
            before += DMat2::from_cols(x, y).inverse() * (want - here);
        }
        let right = before - pixel;
        off += right.distance(DVec2::new(moved[0].into(), moved[1].into()));
        all += right.length();
    }
    println!("off by {} of the way", off / all);
    assert!(off < 0.01 * all, "off by {} of the way", off / all);
}
