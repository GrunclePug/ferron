//! Surfaces that numbers on a grid describe, against exact shapes and against the `f64` version.

use ferron_gpu::{GpuContext, read_float_texture};
use ferron_photons::volume::presets::{clear, facing, matte};
use ferron_photons::volume::scene::{
    Colours, Eye, Haze, Lamp, Matter, Scene, SceneError, Sky, Thing,
};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::spectrum::Glass;
use ferron_photons::volume::tracer::{Joints, Look, Method, TraceSettings, Tracer};
use ferron_photons::volume::{Grids, Guides, Level, LevelBuffers, LiveFilm, Pacer};
use glam::{DVec3, Quat, Vec2, Vec3, vec3};
use wgpu::util::DeviceExt;

fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// A value for each node, from its place in the block.
fn nodes<T>(level: Level, of: impl Fn(Vec3) -> T) -> Vec<T> {
    let [across, up, deep] = level.nodes;
    let last = Vec3::from_array(level.nodes.map(|nodes| (nodes - 1) as f32));
    let mut all = vec![];
    for z in 0..deep {
        for y in 0..up {
            for x in 0..across {
                let part = vec3(x as f32, y as f32, z as f32) / last;
                all.push(of((2.0 * part - 1.0) * level.half));
            }
        }
    }
    all
}

fn buffer<T: bytemuck::Pod>(gpu: &GpuContext, data: &[T]) -> wgpu::Buffer {
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    (gpu.device).create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("numbers"),
        contents: bytemuck::cast_slice(data),
        usage,
    })
}

/// The numbers of a level without colours or motion.
fn only(distances: &wgpu::Buffer) -> LevelBuffers<'_> {
    LevelBuffers {
        distances,
        colours: None,
        velocities: None,
    }
}

/// Square roots of a colour in 8 bits each.
fn packed(colour: [f32; 3], weight: u8) -> u32 {
    let [r, g, b] = colour.map(|part| (255.0 * part.sqrt()).round() as u8);
    u32::from_le_bytes([r, g, b, weight])
}

/// Waves in all directions, about as far from zero as the surface is away.
fn wild(place: Vec3) -> f32 {
    let waves = [
        vec3(5.1, 2.3, -3.7),
        vec3(-2.9, 6.1, 1.7),
        vec3(3.3, -4.7, 5.3),
        vec3(1.3, 3.1, 7.9),
    ];
    let sum: f32 = (0..)
        .zip(waves)
        .map(|(i, k)| libm::sinf(k.dot(place) + i as f32))
        .sum();
    0.1 * sum
}

fn trace(
    gpu: &GpuContext,
    scene: &Scene,
    levels: &[LevelBuffers<'_>],
    eye: Eye,
    settings: TraceSettings,
    [size, passes]: [u32; 2],
) -> Vec<[f32; 3]> {
    let paths = size * size;
    let mut tracer =
        Tracer::with_grids(gpu, [size; 2], paths, Grids::Surfaces).expect("fits the limits");
    tracer.set_scene(scene).expect("a scene that can be drawn");
    tracer.set_levels(gpu, levels).expect("fits the limits");
    tracer.set_eye(eye);
    tracer.set_settings(settings);
    for _ in 0..passes {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        tracer.encode(gpu, &mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
    }
    tracer.read(gpu).expect("reads the film")
}

fn method(aim_eye: bool, connect: bool, merge: bool) -> TraceSettings {
    TraceSettings {
        method: Method::Joined(Joints {
            aim_eye,
            connect,
            merge,
        }),
        ..Default::default()
    }
}

const PLAIN: TraceSettings = TraceSettings {
    method: Method::Plain { aim: true },
    bounces: 16,
    seed: 0,
    radius: 0.01,
};

fn mean(film: &[[f32; 3]]) -> [f64; 3] {
    [0, 1, 2].map(|i| film.iter().map(|xyz| f64::from(xyz[i])).sum::<f64>() / film.len() as f64)
}

/// Means of `side` by `side` parts of a square film, so that noise counts less.
fn parts(film: &[[f32; 3]], side: usize) -> Vec<f64> {
    let width = film.len().isqrt();
    let mut sums = vec![0.0; side * side];
    for (index, xyz) in film.iter().enumerate() {
        let (x, y) = (index % width * side / width, index / width * side / width);
        sums[y * side + x] += f64::from(xyz[1]);
    }
    let pixels = (width / side * (width / side)) as f64;
    sums.iter().map(|sum| sum / pixels).collect()
}

const SIZE: [u32; 2] = [160, 120];

/// Depth and normal of each pixel, how it moved, and its colour.
type Seen = [Vec<[f32; 4]>; 3];

/// What the guides show of the last one of some pictures.
fn guides(gpu: &GpuContext, scenes: &[Scene], levels: &[LevelBuffers<'_>], eye: Eye) -> Seen {
    let mut tracer = Tracer::new(gpu, SIZE[0], SIZE[1], 64).expect("fits the limits");
    let mut guides = Guides::new(gpu, SIZE[0], SIZE[1]).expect("lavapipe has enough textures");
    tracer.set_eye(eye);
    for scene in scenes {
        tracer.set_scene(scene).expect("a scene that can be drawn");
        tracer.set_levels(gpu, levels).expect("fits the limits");
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        guides
            .encode(gpu, &mut encoder, &mut tracer)
            .expect("fits the limits");
        gpu.queue.submit(Some(encoder.finish()));
    }
    [guides.normal(), guides.motion(), guides.diffuse()]
        .map(|texture| read_float_texture(gpu, texture).expect("reads it"))
}

fn direction(eye: Eye, index: usize) -> DVec3 {
    let [width, height] = SIZE.map(|size| size as usize);
    let at = |i: usize, n: usize| (i as f32 + 0.5) / n as f32 * 2.0 - 1.0;
    let place = Vec2::new(at(index % width, width), -at(index / width, height));
    eye.direction(place, width as f32 / height as f32)
}

/// The shader finds the same places and normals as the exact functions in `f64`, in a turned block
/// whose sides cut through the matter.
#[test]
fn the_shader_meets_the_same_surface_as_the_exact_version() {
    let gpu = gpu();
    let level = Level {
        half: vec3(1.0, 0.7, 0.8),
        nodes: [51, 34, 40],
    };
    let distances = nodes(level, wild);
    let numbers = buffer(&gpu, &distances);
    let turn = Quat::from_euler(glam::EulerRot::XYZ, 0.3, 0.7, -0.2);
    let place = vec3(0.1, -0.2, 0.05);
    let thing = Thing::new(Shape::Level(level), matte([0.5; 3]), place).turned(turn);
    let scene = Scene {
        things: vec![thing],
        ..Default::default()
    };
    let (mut met, mut other) = (0, 0);
    let (mut far, mut turned) = (0.0_f64, 0.0_f64);
    // From outside, from close to a side, and from a hole within the block.
    let hole = nodes(level, |place| (wild(place), place));
    let hole = hole.iter().filter(|(_, at)| at.length() < 0.5);
    let hole = hole
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .expect("has nodes")
        .1;
    for from in [
        vec3(0.5, 1.6, 3.0),
        vec3(-1.3, 0.4, 0.2),
        place + turn * hole,
    ] {
        let eye = Eye::looking(from, vec3(0.05, -0.1, 0.0), 1.0);
        let [normals, motion, _] =
            guides(&gpu, std::slice::from_ref(&scene), &[only(&numbers)], eye);
        let turn = turn.as_dquat().normalize();
        for (index, normal) in normals.iter().enumerate() {
            let along = direction(eye, index);
            let start = turn.inverse() * (from - place).as_dvec3();
            let inside = false;
            let wanted = level.cross(&distances, start, turn.inverse() * along, inside);
            let depth = f64::from(motion[index][2]);
            let found = (depth < 1e20).then(|| depth / along.dot(eye.ahead.as_dvec3()));
            match (wanted, found) {
                (Some(wanted), Some(found)) if (wanted.at - found).abs() < 1e-3 => {
                    met += 1;
                    far = far.max((wanted.at - found).abs());
                    let normal = Vec3::from_slice(&normal[..3]).as_dvec3();
                    turned = turned.max((turn * wanted.normal - normal).length());
                }
                (None, None) => {}
                _ => other += 1,
            }
        }
    }
    println!("{met} the same, {other} not, off by up to {far:.6} m and {turned:.4}");
    assert!(met > 30_000 && other * 2000 < met, "{other} of {met}");
    assert!(far < 5e-5 && turned < 0.005);
}

/// A ball that is given by numbers looks like the exact one, whatever it is made of: bent, mirrored
/// and scattered light, and the bright spot that glass makes below it.
#[test]
fn a_ball_of_numbers_looks_like_a_ball() {
    let gpu = gpu();
    let level = Level {
        half: Vec3::splat(0.45),
        nodes: [61; 3],
    };
    let radius = 0.4;
    let numbers = buffer(&gpu, &nodes(level, |place| place.length() - radius));
    let lamp = Lamp {
        colours: Colours::Even,
        radiance: 40.0,
        spread: 90.0,
    };
    let eye = Eye::looking(vec3(0.4, 1.3, 2.4), vec3(0.0, 0.2, 0.0), 0.7);
    for (name, matter) in [
        ("glass", clear(Glass::Crown)),
        ("matte", matte([0.7, 0.5, 0.3])),
        (
            "mirror",
            Matter::Mirror {
                colour: [0.9; 3],
                roughness: 0.2,
            },
        ),
    ] {
        let film = |shape: Shape, seed| {
            let floor = Matter::Matte {
                colour: [0.8; 3],
                squares: Some((0.25, [0.3; 3])),
            };
            let block = Shape::block(vec3(3.0, 0.1, 3.0));
            let things = vec![
                Thing::new(block, floor, -0.1 * Vec3::Y),
                Thing::new(shape, matter, vec3(0.0, 0.5, 0.0)),
                Thing::new(
                    Shape::Disc(0.2, 0.0),
                    Matter::Lamp(lamp),
                    vec3(0.5, 2.5, 0.3),
                )
                .turned(facing(-Vec3::Y)),
            ];
            let scene = Scene {
                things,
                sky: Sky::Even(0.2),
                ..Default::default()
            };
            let settings = TraceSettings {
                seed,
                ..Default::default()
            };
            trace(&gpu, &scene, &[only(&numbers)], eye, settings, [96, 24])
        };
        let ball = film(Shape::Ball(radius), 0);
        let other = parts(&film(Shape::Ball(radius), 1), 16);
        let found = film(Shape::Level(level), 0);
        let [bright, seen] = [&ball, &found].map(|film| mean(film)[1]);
        let (ball, found) = (parts(&ball, 16), parts(&found, 16));
        let off = |a: &[f64], b: &[f64]| {
            let sum: f64 = a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum();
            (sum / a.len() as f64).sqrt()
        };
        let [noise, off] = [off(&ball, &other), off(&ball, &found)];
        println!("{name}: {bright:.4} and {seen:.4}, {off:.4} apart with noise of {noise:.4}");
        assert!((bright - seen).abs() < 0.01 * bright, "{name}");
        assert!(off < 1.5 * noise + 0.01 * bright, "{name}: {off} {noise}");
    }
}

/// Things that absorb nothing under an even sky can't be seen, however wild their surface is.
#[test]
fn nothing_is_lost_or_made() {
    let gpu = gpu();
    let level = Level {
        half: vec3(0.8, 0.6, 0.7),
        nodes: [49, 37, 43],
    };
    let distances = buffer(&gpu, &nodes(level, wild));
    let colours = buffer(&gpu, &nodes(level, |_| packed([1.0; 3], 255)));
    let numbers = LevelBuffers {
        colours: Some(&colours),
        ..only(&distances)
    };
    let sky = Scene {
        sky: Sky::Even(1.0),
        ..Default::default()
    };
    let settings = TraceSettings {
        bounces: 200,
        ..PLAIN
    };
    let deepest = nodes(level, |place| (wild(place), place));
    let deepest = deepest.iter().filter(|(_, at)| at.length() < 0.5);
    let deepest = deepest.min_by(|a, b| a.0.total_cmp(&b.0));
    let inside = deepest.expect("has nodes").1;
    // This is in a hole.
    let hole = Vec3::ZERO;
    assert!(wild(hole) > 0.05 && wild(inside) < -0.05);
    let one = {
        let eye = Eye::looking(Vec3::Z, Vec3::ZERO, 0.5);
        mean(&trace(&gpu, &sky, &[], eye, settings, [8, 24]))[1]
    };
    // Glass squeezes light, so there is n² of it inside.
    let index = Glass::Flint.index(560.0);
    let glass = clear(Glass::Flint);
    for (name, matter, from, wanted) in [
        ("glass", glass, vec3(0.3, 0.9, 3.0), 1.0),
        ("glass from a hole", glass, hole, 1.0),
        ("glass from within", glass, inside, index * index),
        ("paint", Matter::Painted, vec3(0.3, 0.9, 3.0), 1.0),
        ("paint from a hole", Matter::Painted, hole, 1.0),
    ] {
        let scene = Scene {
            things: vec![Thing::new(Shape::Level(level), matter, Vec3::ZERO)],
            ..sky.clone()
        };
        let eye = Eye::looking(from, vec3(0.05, 0.02, 0.1), 0.5);
        let film = trace(&gpu, &scene, &[numbers], eye, settings, [40, 24]);
        let seen = mean(&film)[1] / one / wanted;
        println!("{name}: {seen:.5} of the light");
        assert!((seen - 1.0).abs() < 0.01, "{name}: {seen}");
    }
}

/// The same for drops of a few cells, where the smooth normals often disagree with the surface. Light
/// must not get stuck in them.
#[test]
fn small_bumpy_drops_lose_nothing() {
    let gpu = gpu();
    let level = Level {
        half: Vec3::splat(0.5),
        nodes: [13; 3],
    };
    let sky = Scene {
        sky: Sky::Even(1.0),
        ..Default::default()
    };
    let settings = TraceSettings {
        bounces: 64,
        ..PLAIN
    };
    let eye = Eye::looking(3.0 * Vec3::Z, Vec3::ZERO, 0.25);
    let one = mean(&trace(&gpu, &sky, &[], eye, settings, [8, 24]))[1];
    for radius in [0.15, 0.22, 0.3] {
        let drop = |place: Vec3| place.length() - radius + 0.4 * wild(3.0 * place);
        let distances = buffer(&gpu, &nodes(level, drop));
        let scene = Scene {
            things: vec![Thing::new(
                Shape::Level(level),
                clear(Glass::Water),
                Vec3::ZERO,
            )],
            ..sky.clone()
        };
        let film = trace(&gpu, &scene, &[only(&distances)], eye, settings, [40, 48]);
        let seen = mean(&film)[1] / one;
        let darkest = parts(&film, 20).into_iter().fold(f64::INFINITY, f64::min) / one;
        println!("radius {radius}: {seen:.4} of the light, {darkest:.4} in the darkest part");
        assert!((seen - 1.0).abs() < 0.005, "radius {radius}: {seen}");
        assert!(darkest > 0.9, "radius {radius}: {darkest}");
    }
}

/// Glass with one colour on all nodes looks like glass that has it as a tint, and layers of two
/// colours take away what both do. Each picture of a film has nearly the same colours by itself.
#[test]
fn stained_glass_has_the_colours_of_its_nodes() {
    let gpu = gpu();
    let level = Level {
        half: vec3(0.5, 0.5, 0.3),
        nodes: [5, 6, 49],
    };
    let deep = 0.25;
    let distances = buffer(&gpu, &nodes(level, |place| place.z.abs() - deep));
    let eye = Eye::looking(vec3(0.0, 0.0, 9.0), Vec3::ZERO, 0.05);
    let film = |matter, colour: &dyn Fn(Vec3) -> [f32; 3]| {
        let colours = nodes(level, |place| packed(colour(place), 200));
        let colours = buffer(&gpu, &colours);
        let numbers = LevelBuffers {
            colours: Some(&colours),
            ..only(&distances)
        };
        let scene = Scene {
            things: vec![Thing::new(Shape::Level(level), matter, Vec3::ZERO)],
            sky: Sky::Even(1.0),
            ..Default::default()
        };
        let film = trace(&gpu, &scene, &[numbers], eye, PLAIN, [8, 64]);
        Vec3::from_array(mean(&film).map(|part| part as f32))
    };
    let glass = Glass::Water;
    let tinted = |tint, depth| Matter::Glass {
        glass,
        tint,
        depth,
        haze: Haze::NONE,
    };
    let [red, blue] = [[0.7, 0.2, 0.15], [0.2, 0.4, 0.8]];
    let mut pacer = Pacer::new(&gpu, 100.0);
    let mut live =
        LiveFilm::with_grids(&gpu, [16, 16], 16, Grids::Surfaces).expect("fits the limits");
    // Half of the depth that the colours are for, the same, and three times as much. Then a tint
    // that is known for each wavelength becomes a bit darker than one of red, green and blue.
    for (depth, bound) in [
        (4.0 * deep, 0.02),
        (2.0 * deep, 0.02),
        (2.0 * deep / 3.0, 0.03),
    ] {
        let stained = film(Matter::Stained { glass, depth }, &|_| red);
        let wanted = film(tinted(red, depth), &|_| red);
        println!("{depth}: {stained:.3} instead of {wanted:.3}");
        assert!((stained - wanted).abs().max_element() < bound);
        let colours = buffer(&gpu, &nodes(level, |_| packed(red, 200)));
        let numbers = LevelBuffers {
            colours: Some(&colours),
            ..only(&distances)
        };
        let scene = Scene {
            things: vec![Thing::new(
                Shape::Level(level),
                Matter::Stained { glass, depth },
                Vec3::ZERO,
            )],
            sky: Sky::Even(1.0),
            ..Default::default()
        };
        let tracer = live.tracer();
        tracer.set_scene(&scene).expect("can be drawn");
        tracer.set_levels(&gpu, &[numbers]).expect("fits");
        tracer.set_eye(eye);
        for _ in 0..4 {
            live.picture(&gpu, &mut pacer, &Look::default())
                .expect("follows light");
            let light = read_float_texture(&gpu, live.light()).expect("reads it");
            let light = light.iter().map(|xyz| Vec3::from_slice(&xyz[..3]));
            let single = light.sum::<Vec3>() / 256.0;
            println!("  {single:.3}");
            // The four wavelengths of a picture can't show a red as deep as the last one.
            let bound = if depth < deep { 0.07 } else { 0.035 };
            assert!((single - stained).abs().max_element() < bound);
        }
    }
    let depth = 2.0 * deep;
    let layers = |place: Vec3| if place.z < 0.0 { red } else { blue };
    let both = [0, 1, 2].map(|i| (red[i] * blue[i]).sqrt());
    let stained = film(Matter::Stained { glass, depth }, &layers);
    let wanted = film(tinted(both, depth), &layers);
    println!("both: {stained:.3} instead of {wanted:.3}");
    assert!((stained - wanted).abs().max_element() < 0.02);
}

/// Squares are where they should be on something flat that is far from the middle of the scene, where
/// numbers are rounded more.
#[test]
fn flat_things_have_clean_squares() {
    let gpu = gpu();
    let squares = Matter::Matte {
        colour: [0.9; 3],
        squares: Some((0.5, [0.0; 3])),
    };
    let turn = facing(Vec3::Y);
    let place = vec3(300.2, -3.1, 200.7);
    let film = |shape, place| {
        let scene = Scene {
            things: vec![Thing::new(shape, squares, place).turned(turn)],
            sky: Sky::Even(1.0),
            ..Default::default()
        };
        let eye = Eye::looking(vec3(290.0, 0.0, 200.0), vec3(292.0, -3.1, 200.0), 0.5);
        parts(&trace(&gpu, &scene, &[], eye, PLAIN, [64, 32]), 32)
    };
    let thick = Shape::block(vec3(20.0, 20.0, 0.1));
    let wanted = film(thick, place - 0.1 * Vec3::Y);
    for shape in [Shape::Sheet([20.0; 2]), Shape::Disc(20.0, 0.0)] {
        let seen = film(shape, place);
        let off = seen.iter().zip(&wanted).map(|(a, b)| (a - b).abs());
        let off = off.sum::<f64>() / seen.len() as f64;
        println!("{off:.4} apart");
        assert!(off < 0.02, "{off}");
    }
}

/// A crossing isn't lost where a surface goes through nodes, and so along the edge of cells: layers of
/// tinted glass look the same there as a bit to the side.
#[test]
fn surfaces_on_nodes_are_found() {
    let gpu = gpu();
    let level = Level {
        half: Vec3::splat(0.5),
        nodes: [5, 6, 161],
    };
    let eye = Eye::looking(vec3(0.0, 0.0, 9.0), Vec3::ZERO, 0.05);
    let glass = Matter::Glass {
        glass: Glass::Water,
        tint: [0.1; 3],
        depth: 0.6,
        haze: Haze::NONE,
    };
    // Where the layers begin and end. All of these are on nodes, and on edges of blocks of cells.
    for faces in [
        &[[0.05, 0.35], [-0.35, -0.05]][..],
        &[[0.05, 0.35]],
        &[[-0.35, -0.05]],
        &[[-0.3, 0.3]],
    ] {
        let [on, beside] = [0.0, 0.001].map(|shift: f32| {
            let distance = |place: Vec3| {
                let layers = faces.iter().map(|[low, high]| {
                    let middle = 0.5 * (low + high) + shift;
                    (place.z - middle).abs() - 0.5 * (high - low)
                });
                layers.fold(1.0, f32::min)
            };
            let distances = buffer(&gpu, &nodes(level, distance));
            let scene = Scene {
                things: vec![Thing::new(Shape::Level(level), glass, Vec3::ZERO)],
                sky: Sky::Even(1.0),
                ..Default::default()
            };
            let film = trace(&gpu, &scene, &[only(&distances)], eye, PLAIN, [16, 16]);
            mean(&film)[1]
        });
        println!("{faces:?}: {on:.4} on nodes and {beside:.4} beside them");
        assert!((on / beside - 1.0).abs() < 0.01, "{faces:?}");
    }
}

/// Water with a wild surface and sand in a basin, with the eye and a lamp in the water: all ways to
/// join paths give the light that the plain way gives. The sand comes first in the list, so the
/// tracer has to sort things and find the right numbers for each.
#[test]
fn every_way_to_join_paths_gives_the_same_light() {
    let gpu = gpu();
    let water = Level {
        half: vec3(1.0, 0.5, 1.0),
        nodes: [41, 21, 41],
    };
    let sand = Level {
        half: vec3(1.0, 0.2, 1.0),
        nodes: [33, 9, 33],
    };
    let waves = nodes(water, |at| at.y - 0.3 - 0.4 * wild(vec3(at.x, 0.0, at.z)));
    let dunes = nodes(sand, |at| at.y - 0.3 * wild(vec3(at.z, 0.3, at.x)));
    let colours = nodes(sand, |at| packed([0.8, 0.5 + 0.3 * at.x, 0.3], 255));
    let [waves, dunes] = [waves, dunes].map(|numbers| buffer(&gpu, &numbers));
    let colours = buffer(&gpu, &colours);
    let sand_numbers = LevelBuffers {
        colours: Some(&colours),
        ..only(&dunes)
    };
    let lamp = |radiance| {
        Matter::Lamp(Lamp {
            colours: Colours::Glow(4000.0),
            radiance,
            spread: 90.0,
        })
    };
    let scene = Scene {
        things: vec![
            Thing::new(Shape::Level(sand), Matter::Painted, vec3(0.0, 0.1, 0.0)),
            Thing::new(Shape::Ball(0.12), lamp(8.0), vec3(-0.4, 0.55, 0.2)),
            Thing::new(
                Shape::Level(water),
                clear(Glass::Water),
                vec3(0.0, 0.5, 0.0),
            ),
            Thing::new(Shape::Ball(0.35), lamp(4.0), vec3(0.5, 1.9, 0.0)),
        ],
        sky: Sky::Even(0.1),
        ..Default::default()
    };
    let eye = Eye::looking(vec3(0.75, 0.5, 0.8), vec3(-0.2, 0.2, -0.3), 1.3);
    let levels = [sand_numbers, only(&waves)];
    let film = |settings, passes| trace(&gpu, &scene, &levels, eye, settings, [64, passes]);
    let plain = mean(&film(PLAIN, 256));
    for (name, settings, passes) in [
        ("aim at a lamp", method(false, false, false), 64),
        ("aim at the eye", method(true, false, false), 64),
        ("join by lines", method(false, true, false), 64),
        ("join where they meet", method(false, false, true), 64),
        ("everything", method(true, true, true), 64),
    ] {
        let seen = mean(&film(settings, passes));
        println!("{name}: {seen:.4?} instead of {plain:.4?}");
        for i in 0..3 {
            assert!((seen[i] / plain[i] - 1.0).abs() < 0.02, "{name}");
        }
    }
}

/// A colour on the nodes looks like the same colour on the whole thing, over many passes and in each
/// balanced one.
#[test]
fn paint_has_the_colour_of_matte_things() {
    let gpu = gpu();
    let level = Level {
        half: vec3(0.5, 0.5, 0.1),
        nodes: [5, 6, 7],
    };
    let distances = buffer(&gpu, &nodes(level, |place| place.z));
    let eye = Eye::looking(vec3(0.0, 0.0, 9.0), Vec3::ZERO, 0.05);
    let mut pacer = Pacer::new(&gpu, 100.0);
    let mut film =
        LiveFilm::with_grids(&gpu, [16, 16], 16, Grids::Surfaces).expect("fits the limits");
    // Sand, snow, mud and a red and a blue that are as strong as paint can be.
    for colour in [
        [0.76, 0.6, 0.42],
        [0.95, 0.95, 0.97],
        [0.16, 0.1, 0.07],
        [0.7, 0.08, 0.06],
        [0.1, 0.35, 0.8],
    ] {
        let colours = buffer(&gpu, &nodes(level, |_| packed(colour, 200)));
        let numbers = LevelBuffers {
            colours: Some(&colours),
            ..only(&distances)
        };
        let scene = |matter| Scene {
            things: vec![Thing::new(Shape::Level(level), matter, Vec3::ZERO)],
            sky: Sky::Even(1.0),
            ..Default::default()
        };
        let whole = |matter| {
            let film = trace(&gpu, &scene(matter), &[numbers], eye, PLAIN, [8, 32]);
            Vec3::from_array(mean(&film).map(|part| part as f32))
        };
        let (paint, plain) = (whole(Matter::Painted), whole(matte(colour)));
        // What a single picture of a film shows.
        let mut single = |matter| {
            let tracer = film.tracer();
            tracer.set_scene(&scene(matter)).expect("can be drawn");
            tracer.set_levels(&gpu, &[numbers]).expect("fits");
            tracer.set_eye(eye);
            [(); 3].map(|()| {
                film.picture(&gpu, &mut pacer, &Look::default())
                    .expect("follows light");
                let light = read_float_texture(&gpu, film.light()).expect("reads it");
                let light = light.iter().map(|xyz| Vec3::from_slice(&xyz[..3]));
                light.sum::<Vec3>() / 256.0
            })
        };
        let (singles, wanted) = (single(Matter::Painted), single(matte(colour)));
        println!("{colour:?}: {paint:.3} instead of {plain:.3}");
        println!("  single pictures: {singles:.3?} instead of {wanted:.3?}");
        assert!((paint - plain).abs().max_element() < 0.012);
        for (single, wanted) in singles.iter().zip(wanted) {
            assert!((single - wanted).abs().max_element() < 0.02);
        }
    }
}

/// Matter that flows within a block that moves and turns: the place in each pixel was where both
/// motions say, and has the colour of the nodes around it.
#[test]
fn guides_know_how_matter_flows() {
    const SECONDS: f32 = 0.02;
    let gpu = gpu();
    let level = Level {
        half: vec3(1.0, 0.6, 0.8),
        nodes: [41, 25, 33],
    };
    // Blending doesn't change what is linear.
    let flow = |at: Vec3| vec3(0.8 + 0.5 * at.y, -0.6 * at.x, 0.4 + 0.3 * at.x);
    let shade = |at: Vec3| vec3(0.5 + 0.2 * at.x, 0.4, 0.5 - 0.3 * at.z);
    let distances = buffer(&gpu, &nodes(level, wild));
    let colours = buffer(&gpu, &nodes(level, |at| packed(shade(at).to_array(), 255)));
    let velocities = nodes(level, |at| {
        let half = |part: f32| u32::from(half(part));
        let v = flow(at);
        [half(v.x) | half(v.y) << 16, half(v.z)]
    });
    let velocities = buffer(&gpu, &velocities);
    let numbers = LevelBuffers {
        distances: &distances,
        colours: Some(&colours),
        velocities: Some((&velocities, SECONDS)),
    };
    let block = |place, angle| Scene {
        things: vec![
            Thing::new(Shape::Level(level), Matter::Painted, place)
                .turned(Quat::from_rotation_y(angle)),
        ],
        ..Default::default()
    };
    let (old_place, old_angle, place, angle) =
        (vec3(0.0, 0.0, 0.1), 0.5, vec3(0.03, 0.02, 0.1), 0.52);
    let eye = Eye::looking(vec3(0.5, 1.4, 2.8), Vec3::ZERO, 0.7);
    let [_, motion, colour] = guides(
        &gpu,
        &[block(old_place, old_angle), block(place, angle)],
        &[numbers],
        eye,
    );
    let aspect = SIZE[0] as f32 / SIZE[1] as f32;
    let [right, up] = eye.edges(aspect);
    let on_picture = |place: Vec3| {
        let away = place - eye.place;
        let depth = away.dot(eye.ahead);
        let at = Vec2::new(
            away.dot(right) / right.length_squared(),
            -away.dot(up) / up.length_squared(),
        );
        (at / depth + 1.0) * 0.5 * Vec2::new(SIZE[0] as f32, SIZE[1] as f32)
    };
    let (mut count, mut worst, mut tinted) = (0, 0.0_f32, 0.0_f32);
    for (index, moved) in motion.iter().enumerate() {
        if moved[2] > 1e20 {
            continue;
        }
        let along = direction(eye, index).as_vec3();
        let now = eye.place + moved[2] / along.dot(eye.ahead) * along;
        let local = Quat::from_rotation_y(-angle) * (now - place);
        let before = old_place + Quat::from_rotation_y(old_angle) * (local - SECONDS * flow(local));
        let wanted = on_picture(before) - on_picture(now);
        worst = worst.max((wanted - Vec2::new(moved[0], moved[1])).length());
        tinted = tinted.max(
            (shade(local) - Vec3::from_slice(&colour[index][..3]))
                .abs()
                .max_element(),
        );
        count += 1;
    }
    println!("{count} pixels, off by up to {worst:.4} of one, colours by {tinted:.4}");
    assert!(count > 4000 && worst < 0.02 && tinted < 0.01);
}

/// A number of 16 bits, for sizes that aren't tiny.
fn half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16) as u16 & 0x8000;
    let exponent = (bits >> 23 & 0xff) as i32 - 112;
    if exponent <= 0 {
        return sign;
    }
    sign | (exponent as u16) << 10 | (bits >> 13) as u16 & 0x3ff
}

/// Until it has numbers, a level is empty, and another scene forgets them.
#[test]
fn levels_without_numbers_are_empty() {
    let gpu = gpu();
    let level = Level {
        half: Vec3::ONE,
        nodes: [9; 3],
    };
    let numbers = buffer(&gpu, &nodes(level, |place| place.length() - 0.7));
    let scene = |glass| Scene {
        things: vec![Thing::new(Shape::Level(level), glass, Vec3::ZERO)],
        ..Default::default()
    };
    let mut tracer = Tracer::new(&gpu, 9, 9, 81).expect("fits the limits");
    tracer.set_eye(Eye::looking(3.0 * Vec3::Z, Vec3::ZERO, 0.1));
    let things = |tracer: &mut Tracer| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        tracer.encode(&gpu, &mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
        let things = tracer.read_things(&gpu).expect("reads the film");
        assert!(things.iter().all(|thing| *thing == things[0]));
        things[0]
    };
    for matter in [matte([0.5; 3]), clear(Glass::Water)] {
        tracer.set_scene(&scene(matter)).expect("can be drawn");
        assert_eq!(things(&mut tracer), None);
        tracer.set_levels(&gpu, &[only(&numbers)]).expect("fits");
        assert_eq!(things(&mut tracer), Some(0));
    }
    tracer
        .set_scene(&scene(matte([0.5; 3])))
        .expect("can be drawn");
    assert_eq!(things(&mut tracer), None);

    let flat = Level {
        nodes: [9, 1, 9],
        ..level
    };
    let wrong = |shape, matter| {
        let things = vec![Thing::new(shape, matter, Vec3::ZERO)];
        Scene {
            things,
            ..Default::default()
        }
        .check()
    };
    assert_eq!(
        wrong(Shape::Level(flat), Matter::Painted),
        Err(SceneError::LevelNodes(0))
    );
    assert_eq!(
        wrong(Shape::Ball(1.0), Matter::Painted),
        Err(SceneError::PaintedShape(0))
    );
    let stained = Matter::Stained {
        glass: Glass::Water,
        depth: 1.0,
    };
    assert_eq!(
        wrong(Shape::Ball(1.0), stained),
        Err(SceneError::PaintedShape(0))
    );
}
