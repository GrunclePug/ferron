//! What a denoiser gets, against geometry.

use ferron_gpu::{GpuContext, read_buffer};
use ferron_photons::volume::Guides;
use ferron_photons::volume::presets::{clear, facing, matte};
use ferron_photons::volume::scene::{Colours, Eye, Lamp, Matter, Scene, Sky, Thing};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::spectrum::Glass;
use ferron_photons::volume::tracer::{Method, TraceSettings, Tracer};
use glam::{DQuat, DVec2, DVec3, Quat, Vec3, vec3};

const SIZE: [u32; 2] = [96, 64];

fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// The values of a texture, with four numbers of 16 or 32 bits for each pixel.
fn read(gpu: &GpuContext, texture: &wgpu::Texture) -> Vec<[f32; 4]> {
    let half = texture.format() == wgpu::TextureFormat::Rgba16Float;
    let bytes = if half { 8 } else { 16 };
    let row = (SIZE[0] * bytes).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = gpu.storage_buffer("test-texture", row / 4 * SIZE[1]);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    gpu.queue.submit(Some(encoder.finish()));
    let words: Vec<u32> =
        read_buffer(gpu, &buffer, (row / 4 * SIZE[1]) as usize).expect("reads it");
    let mut values = Vec::new();
    for y in 0..SIZE[1] {
        let start = (y * row / 4) as usize;
        for x in 0..SIZE[0] as usize {
            values.push(std::array::from_fn(|i| {
                if half {
                    let at = 4 * x + i;
                    from_half((words[start + at / 2] >> (16 * (at % 2))) as u16)
                } else {
                    f32::from_bits(words[start + 4 * x + i])
                }
            }));
        }
    }
    values
}

fn from_half(bits: u16) -> f32 {
    let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
    let (power, rest) = (i32::from(bits >> 10 & 31), f32::from(bits & 1023) / 1024.0);
    match power {
        0 => sign * libm::ldexpf(rest, -14),
        _ => sign * libm::ldexpf(1.0 + rest, power - 15),
    }
}

/// Everything that a denoiser gets for a frame.
struct Frame {
    diffuse: Vec<[f32; 4]>,
    specular: Vec<[f32; 4]>,
    normal: Vec<[f32; 4]>,
    depth: Vec<f32>,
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
    let motion: Vec<[f32; 4]> = read(gpu, guides.motion());
    Frame {
        diffuse: read(gpu, guides.diffuse()),
        specular: read(gpu, guides.specular()),
        normal: read(gpu, guides.normal()),
        depth: motion.iter().map(|[_, _, depth, _]| *depth).collect(),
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
                assert_eq!(frame.depth[index], 1e30);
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
            deepest =
                deepest.max((on_picture(new_eye, place).1 - f64::from(frame.depth[index])).abs());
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
