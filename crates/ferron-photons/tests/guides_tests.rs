//! What a denoiser gets, against geometry.

use ferron_gpu::{GpuContext, read_float_texture};
use ferron_photons::volume::Guides;
use ferron_photons::volume::presets::{clear, facing, matte};
use ferron_photons::volume::scene::{
    Colours, Eye, Gas, Haze, Lamp, Matter, Scene, Sky, Thing, Toward,
};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::spectrum::Glass;
use ferron_photons::volume::tracer::{Method, TraceSettings, Tracer};
use glam::{DQuat, DVec2, DVec3, Quat, Vec3, vec3};

const SIZE: [u32; 2] = [96, 64];

fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// Everything that a denoiser gets for a frame.
struct Frame {
    diffuse: Vec<[f32; 4]>,
    specular: Vec<[f32; 4]>,
    normal: Vec<[f32; 4]>,
    depth: Vec<f32>,
    /// How much deeper the place was before.
    deeper: Vec<f32>,
    motion: Vec<[f32; 2]>,
}

/// The guides of the second of two frames.
fn second(gpu: &GpuContext, frames: [(&Scene, Eye); 2], jitter: Option<[f32; 2]>) -> Frame {
    let mut tracer = Tracer::new(gpu, SIZE[0], SIZE[1], 64).expect("fits the limits");
    let mut guides = Guides::new(gpu, SIZE[0], SIZE[1]).expect("lavapipe has enough textures");
    tracer.set_jitter(jitter);
    for (scene, eye) in frames {
        tracer.set_scene(scene).expect("a scene that can be drawn");
        tracer.set_eye(eye);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        guides
            .encode(gpu, &mut encoder, &mut tracer)
            .expect("fits the limits");
        gpu.queue.submit(Some(encoder.finish()));
    }
    let read = |texture| read_float_texture(gpu, texture).expect("reads it");
    let motion = read(guides.motion());
    Frame {
        diffuse: read(guides.diffuse()),
        specular: read(guides.specular()),
        normal: read(guides.normal()),
        depth: motion.iter().map(|[_, _, depth, _]| *depth).collect(),
        deeper: motion.iter().map(|[_, _, _, deeper]| *deeper).collect(),
        motion: motion.iter().map(|[x, y, _, _]| [*x, *y]).collect(),
    }
}

/// Where a place is in the picture, in pixels from the upper left, and how far ahead.
fn on_picture(eye: Eye, place: DVec3) -> (DVec2, f64) {
    let away = place - eye.place.as_dvec3();
    let ahead = eye.ahead.as_dvec3().normalize();
    let [right, up] = eye
        .edges(SIZE[0] as f32 / SIZE[1] as f32)
        .map(|edge| edge.as_dvec3());
    let depth = away.dot(ahead);
    let at = DVec2::new(
        away.dot(right) / right.length_squared(),
        -away.dot(up) / up.length_squared(),
    ) / depth;
    let size = DVec2::new(f64::from(SIZE[0]), f64::from(SIZE[1]));
    ((at + 1.0) * 0.5 * size, depth)
}

fn ray(eye: Eye, at: DVec2) -> DVec3 {
    let size = DVec2::new(f64::from(SIZE[0]), f64::from(SIZE[1]));
    let at = at / size * 2.0 - 1.0;
    eye.direction(
        glam::vec2(at.x as f32, -at.y as f32),
        SIZE[0] as f32 / SIZE[1] as f32,
    )
}

fn pixels() -> impl Iterator<Item = (usize, DVec2)> {
    (0..SIZE[0] * SIZE[1]).map(|index| {
        let at = DVec2::new(f64::from(index % SIZE[0]), f64::from(index / SIZE[0]));
        (index as usize, at)
    })
}

/// Things that move and turn under a camera that does the same: each place must have been where
/// the motion says, and lie as deep as the exact ray says.
#[test]
fn motion_and_depth_follow_things_and_the_camera() {
    let gpu = gpu();
    let block = |place, turn| {
        Thing::new(
            Shape::block(vec3(0.5, 0.3, 0.4)),
            matte([0.8, 0.4, 0.1]),
            place,
        )
        .turned(turn)
    };
    let floor = Thing::new(
        Shape::block(vec3(4.0, 0.1, 4.0)),
        matte([0.5; 3]),
        -0.5 * Vec3::Y,
    );
    let scene = |place, turn| Scene {
        things: vec![floor.clone(), block(place, turn)],
        ..Default::default()
    };
    let old = scene(vec3(-0.1, 0.1, 0.05), Quat::from_rotation_y(0.3));
    let new = scene(vec3(0.05, 0.15, 0.0), Quat::from_rotation_y(0.45));
    let old_eye = Eye::looking(vec3(0.3, 1.5, 3.0), Vec3::ZERO, 0.8);
    let new_eye = Eye::looking(vec3(0.5, 1.4, 2.9), vec3(0.1, 0.0, 0.0), 0.8);
    for jitter in [None, Some([0.2, 0.9])] {
        let frame = second(&gpu, [(&old, old_eye), (&new, new_eye)], jitter);
        let within = jitter.map_or(DVec2::splat(0.5), |[x, y]| {
            DVec2::new(f64::from(x), f64::from(y))
        });
        let (mut worst, mut deepest, mut count) = (0.0_f64, 0.0_f64, [0; 3]);
        for (index, pixel) in pixels() {
            let here = pixel + within;
            let along = ray(new_eye, here);
            let from = new_eye.place.as_dvec3();
            let hit = new
                .things
                .iter()
                .enumerate()
                .filter_map(|(number, thing)| {
                    let (at, normal) = thing.cross(from, along, false)?;
                    Some((at, number, normal))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
            let motion = DVec2::from(frame.motion[index].map(f64::from));
            let Some((at, number, normal)) = hit else {
                // The sky only moves when the camera turns.
                count[2] += 1;
                let was = on_picture(old_eye, old_eye.place.as_dvec3() + along).0;
                worst = worst.max((was - here - motion).length());
                assert_eq!((frame.depth[index], frame.deeper[index]), (1e30, 0.0));
                assert_eq!(frame.diffuse[index][..3], [0.0; 3]);
                continue;
            };
            let place = from + at * along;
            let (now, before) = (&new.things[number], &old.things[number]);
            let turn = |thing: &Thing| -> DQuat { thing.turn.as_dquat().normalize() };
            let inward = turn(now).inverse() * (place - now.place.as_dvec3());
            let was = before.place.as_dvec3() + turn(before) * inward;
            let seen = DVec3::from_slice(
                &frame.normal[index][..3]
                    .iter()
                    .map(|x| f64::from(*x))
                    .collect::<Vec<_>>(),
            );
            if seen.distance(normal) > 0.01 {
                // Rounding chose the other side of an edge.
                continue;
            }
            count[number] += 1;
            worst = worst.max((on_picture(old_eye, was).0 - here - motion).length());
            let (depth, deeper) = (frame.depth[index], frame.deeper[index]);
            let old_depth = on_picture(old_eye, was).1;
            deepest = deepest
                .max((on_picture(new_eye, place).1 - f64::from(depth)).abs())
                .max((old_depth - f64::from(depth) - f64::from(deeper)).abs());
            let colour = [[0.5; 3], [0.8, 0.4, 0.1]][number];
            for (part, wanted) in frame.diffuse[index].iter().zip(colour) {
                assert!((part - wanted).abs() < 1e-3);
            }
            assert_eq!(frame.normal[index][3], 1.0, "matte is as rough as it gets");
        }
        println!("{count:?} pixels: motion within {worst:.5} pixels, depth within {deepest:.6} m");
        assert!(count.iter().all(|count| *count > 200), "{count:?}");
        assert!(worst < 2e-3 && deepest < 1e-5);
    }
}

/// A thing in a mirror must look to a denoiser like the same thing behind the wall.
#[test]
fn mirrors_show_things_behind_the_wall() {
    let gpu = gpu();
    let turn = |x: f32| Quat::from_rotation_z(x);
    let block = |place, turn| {
        Thing::new(
            Shape::block(vec3(0.5, 0.3, 0.4)),
            matte([0.8, 0.4, 0.1]),
            place,
        )
        .turned(turn)
    };
    // The mirror is the plane z = 0, and a block has the same shape in a mirror. Turning around z
    // looks the same there.
    let mirror = Thing::new(
        Shape::Sheet([3.0, 3.0]),
        Matter::Mirror {
            colour: [0.5; 3],
            roughness: 0.0,
        },
        Vec3::ZERO,
    );
    let mirrored = |place, angle| Scene {
        things: vec![mirror.clone(), block(place, turn(angle))],
        ..Default::default()
    };
    let real = |place: Vec3, angle| Scene {
        things: vec![block(place * vec3(1.0, 1.0, -1.0), turn(angle))],
        ..Default::default()
    };
    let eyes = [
        Eye::looking(vec3(0.0, 0.2, 2.0), vec3(0.0, 0.0, 0.0), 0.8),
        Eye::looking(vec3(0.1, 0.25, 1.9), vec3(0.05, 0.0, 0.0), 0.8),
    ];
    // Behind the camera, so that only the mirror shows it.
    let moves = [(vec3(0.0, 0.1, 3.0), 0.1), (vec3(0.2, 0.0, 3.3), 0.3)];
    let scenes = moves.map(|(place, angle)| mirrored(place, angle));
    let in_mirror = second(&gpu, [(&scenes[0], eyes[0]), (&scenes[1], eyes[1])], None);
    let scenes = moves.map(|(place, angle)| real(place, angle));
    let behind = second(&gpu, [(&scenes[0], eyes[0]), (&scenes[1], eyes[1])], None);
    let (mut seen, mut worst) = (0, 0.0_f32);
    for (index, _) in pixels() {
        if behind.diffuse[index][0] == 0.0 || in_mirror.diffuse[index][0] == 0.0 {
            continue;
        }
        seen += 1;
        for i in 0..2 {
            worst = worst.max((in_mirror.motion[index][i] - behind.motion[index][i]).abs());
        }
        worst = worst.max((in_mirror.depth[index] - behind.depth[index]).abs());
        // The mirror takes half of the light.
        assert!((in_mirror.diffuse[index][0] - 0.4).abs() < 1e-3);
        assert!((in_mirror.normal[index][2] + behind.normal[index][2]).abs() < 2e-3);
    }
    println!("{seen} pixels, off by {worst:.5}");
    assert!(seen > 100 && worst < 1e-3, "{seen} {worst}");
}

/// Behind a pane of glass, a wall is nearly where it is without it. Polished metal shows what is
/// around it, and rough metal itself.
#[test]
fn glass_is_looked_through_and_rough_metal_is_not() {
    let gpu = gpu();
    let wall = Thing::new(
        Shape::block(vec3(3.0, 3.0, 0.1)),
        matte([0.6; 3]),
        -2.0 * Vec3::Z,
    );
    let pane = Thing::new(
        Shape::block(vec3(3.0, 3.0, 0.01)),
        clear(Glass::Crown),
        Vec3::ZERO,
    );
    let ball = |roughness| {
        let matter = Matter::Mirror {
            colour: [0.9, 0.8, 0.7],
            roughness,
        };
        Thing::new(Shape::Ball(0.5), matter, -Vec3::Z)
    };
    let eye = Eye::looking(3.0 * Vec3::Z, Vec3::ZERO, 0.6);
    let middle = (SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) as usize;
    let look = |things: Vec<Thing>| {
        let scene = Scene {
            things,
            ..Default::default()
        };
        second(&gpu, [(&scene, eye), (&scene, eye)], None)
    };
    let through = look(vec![wall.clone(), pane.clone()]);
    println!(
        "wall: {:?} m, {:?}",
        through.depth[middle], through.diffuse[middle]
    );
    assert!((through.depth[middle] - 4.9).abs() < 1e-3);
    // Two surfaces that reflect 4% each.
    assert!((through.diffuse[middle][0] - 0.6 * 0.958 * 0.958).abs() < 2e-3);
    assert_eq!(through.motion[middle], [0.0, 0.0]);

    let rough = look(vec![wall.clone(), pane, ball(0.4)]);
    assert!((rough.normal[middle][3] - 0.4).abs() < 1e-3);
    assert!(
        (rough.depth[middle] - 3.5).abs() < 2e-2,
        "{:?}",
        rough.depth[middle]
    );
    assert!((rough.specular[middle][0] - 0.9 * 0.958 * 0.958).abs() < 2e-3);
    assert_eq!(rough.diffuse[middle][..3], [0.0; 3]);

    // This one shows the dark sky behind the camera.
    let polished = look(vec![wall, ball(0.0)]);
    assert_eq!(polished.depth[middle], 1e30);
}

/// Fog, haze and smoke hide what is behind them, bit by bit.
#[test]
fn smoke_covers_what_is_behind_it() {
    const CELLS: u32 = 4;
    let gpu = gpu();
    let wall = Thing::new(
        Shape::block(vec3(3.0, 3.0, 0.1)),
        matte([0.6, 0.3, 0.0]),
        -2.0 * Vec3::Z,
    );
    let block = |matter| Thing::new(Shape::block(Vec3::splat(0.5)), matter, Vec3::ZERO);
    // Twice as much smoke in the cells of the far half, and an eighth of it is black.
    let smoke = gpu.storage_buffer("smoke", 4 * CELLS.pow(3));
    let cells: Vec<[f32; 4]> = (0..CELLS.pow(3))
        .map(|cell| {
            [
                if cell / CELLS.pow(2) < CELLS / 2 {
                    2.0
                } else {
                    1.0
                },
                0.0,
                0.0,
                0.0,
            ]
        })
        .collect();
    gpu.queue
        .write_buffer(&smoke, 0, bytemuck::cast_slice(&cells));
    let gas = |thickness| {
        Matter::Gas(Gas {
            cells: [CELLS; 3],
            thickness,
            white: 0.875,
            brightness: 0.0,
            by_mass: false,
        })
    };
    let haze = |scatter| Haze {
        scatter,
        toward: Toward::Ahead(0.0),
    };
    let eye = Eye::looking(3.0 * Vec3::Z, Vec3::ZERO, 0.6);
    let middle = (SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) as usize;
    let look = |fog, things| {
        let scene = Scene {
            things,
            air: fog,
            ..Default::default()
        };
        let mut tracer = Tracer::new(&gpu, SIZE[0], SIZE[1], 64).expect("fits the limits");
        let mut guides = Guides::new(&gpu, SIZE[0], SIZE[1]).expect("enough textures");
        tracer.set_scene(&scene).expect("a scene that can be drawn");
        tracer.set_gas(&gpu, &smoke);
        tracer.set_eye(eye);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        guides
            .encode(&gpu, &mut encoder, &mut tracer)
            .expect("fits the limits");
        gpu.queue.submit(Some(encoder.finish()));
        let read = |texture| read_float_texture(&gpu, texture).expect("reads it");
        (
            read(guides.diffuse())[middle],
            read(guides.normal()),
            read(guides.motion())[middle][2],
        )
    };
    let clear = |optical: f32| libm::expf(-optical);
    let half = std::f32::consts::LN_2;
    // The depth of what is in front of the wall, how white it is, and where a place in it is.
    let cases = [
        ("fog", haze(0.1), None, 0.49, 1.0, None),
        ("thick fog", haze(1.0), None, 4.9, 1.0, Some(half)),
        (
            "haze",
            Haze::NONE,
            Some(Matter::Cloud(haze(0.4))),
            0.4,
            1.0,
            None,
        ),
        (
            "thick haze",
            Haze::NONE,
            Some(Matter::Cloud(haze(4.0))),
            4.0,
            1.0,
            Some(2.5 + half / 4.0),
        ),
        ("smoke", Haze::NONE, Some(gas(0.4)), 0.6, 0.875, None),
        // The near half stops 0.5, and the rest is in the far one.
        (
            "thick smoke",
            Haze::NONE,
            Some(gas(1.0)),
            1.5,
            0.875,
            Some(3.0 + (half - 0.5) / 2.0),
        ),
    ];
    for (name, fog, matter, optical, white, place) in cases {
        let things = [Some(wall.clone()), matter.map(block)];
        let (diffuse, normals, depth) = look(fog, things.into_iter().flatten().collect());
        let normal = normals[middle];
        println!("{name}: {diffuse:.4?}, {normal:.4?}, {depth} m");
        for (found, behind) in diffuse.into_iter().zip([0.6, 0.3, 0.0]) {
            let wanted = behind * clear(optical) + white * (1.0 - clear(optical));
            assert!((found - wanted).abs() < 3e-3, "{name}: {found}, {wanted}");
        }
        assert!((normal[2] - 1.0).abs() < 1e-3, "{name}");
        // On walls that one sees at an angle, too.
        let lengths = normals
            .iter()
            .map(|[x, y, z, _]| Vec3::new(*x, *y, *z).length());
        assert!(
            lengths
                .into_iter()
                .all(|length| (length - 1.0).abs() < 2e-3),
            "{name}"
        );
        assert!((depth - place.unwrap_or(4.9)).abs() < 5e-3, "{name}");
    }
}

/// Frames of one pass each differ, and their mean is the picture that a long run gets.
#[test]
fn frames_of_one_pass_add_up() {
    let gpu = gpu();
    let lamp = Lamp {
        colours: Colours::Even,
        radiance: 5.0,
        spread: 90.0,
    };
    let scene = Scene {
        things: vec![
            Thing::new(
                Shape::block(vec3(1.0, 0.1, 1.0)),
                matte([0.8; 3]),
                -0.1 * Vec3::Y,
            ),
            Thing::new(Shape::Disc(0.4, 0.0), Matter::Lamp(lamp), 1.5 * Vec3::Y)
                .turned(facing(-Vec3::Y)),
        ],
        sky: Sky::Even(0.1),
        ..Default::default()
    };
    let mut tracer =
        Tracer::new(&gpu, SIZE[0], SIZE[1], SIZE[0] * SIZE[1]).expect("fits the limits");
    tracer.set_scene(&scene).expect("a scene that can be drawn");
    tracer.set_eye(Eye::looking(vec3(0.0, 1.0, 2.0), Vec3::ZERO, 0.8));
    tracer.set_settings(TraceSettings {
        method: Method::Plain { aim: true },
        ..Default::default()
    });
    let mean = |film: &[[f32; 3]]| {
        film.iter().map(|xyz| f64::from(xyz[1])).sum::<f64>() / film.len() as f64
    };
    let pass = |tracer: &mut Tracer| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        tracer.encode(&gpu, &mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
        tracer.read(&gpu).expect("reads the film")
    };
    const FRAMES: u32 = 16;
    let mut sum = vec![[0.0_f32; 3]; (SIZE[0] * SIZE[1]) as usize];
    let mut last = Vec::new();
    for frame in 0..FRAMES {
        tracer.next_frame(frame);
        let film = pass(&mut tracer);
        assert_eq!(tracer.passes(), 1);
        assert!(film != last, "frame {frame} repeats the one before");
        for (sum, part) in sum.iter_mut().zip(&film) {
            for i in 0..3 {
                sum[i] += part[i] / FRAMES as f32;
            }
        }
        last = film;
    }
    tracer.restart();
    for _ in 1..FRAMES {
        pass(&mut tracer);
    }
    let whole = pass(&mut tracer);
    let off = whole
        .iter()
        .zip(&sum)
        .map(|(a, b)| (a[1] - b[1]).abs())
        .fold(0.0, f32::max);
    println!(
        "mean {:.5}, frames {:.5}, pixels within {off:.6}",
        mean(&whole),
        mean(&sum)
    );
    // The plain way takes the same paths, so this is rounding only.
    assert!(off < 1e-4);
}

/// With a jitter, a pixel at the edge of a lamp shows it wholly or not at all.
#[test]
fn all_paths_go_through_the_same_place_in_their_pixel() {
    let gpu = gpu();
    let lamp = Lamp {
        colours: Colours::Even,
        radiance: 1.0,
        spread: 90.0,
    };
    let scene = Scene {
        things: vec![Thing::new(
            Shape::Disc(0.5, 0.0),
            Matter::Lamp(lamp),
            Vec3::ZERO,
        )],
        ..Default::default()
    };
    let partly = |jitter| {
        let mut tracer = Tracer::new(&gpu, SIZE[0], SIZE[1], 64).expect("fits the limits");
        tracer.set_scene(&scene).expect("a scene that can be drawn");
        tracer.set_eye(Eye::looking(2.0 * Vec3::Z, Vec3::ZERO, 0.8));
        tracer.set_settings(TraceSettings {
            method: Method::Plain { aim: true },
            ..Default::default()
        });
        tracer.set_jitter(jitter);
        for _ in 0..8 {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            tracer.encode(&gpu, &mut encoder);
            gpu.queue.submit(Some(encoder.finish()));
        }
        let film = tracer.read(&gpu).expect("reads the film");
        let most = film.iter().map(|xyz| xyz[1]).fold(0.0, f32::max);
        film.iter()
            .filter(|xyz| xyz[1] > 0.01 * most && xyz[1] < 0.99 * most)
            .count()
    };
    let (free, fixed) = (partly(None), partly(Some([0.25, 0.75])));
    println!("{free} pixels are partly bright, and {fixed} with a jitter");
    assert!(free > 50 && fixed == 0);
}
