//! Crystals that split light in two.

use std::f32::consts::FRAC_PI_2;

use ferron_photons::volume::optics::crystal::{Block, Wave, enter, leave};
use ferron_photons::volume::optics::{Crystal, Optic, Polariser};
use ferron_photons::volume::presets::matte;
use ferron_photons::volume::scene::{Colours, Eye, Matter, Scene, Sky, Thing};
use ferron_photons::volume::shape::Shape;
use glam::{DVec3, Quat, Vec3, vec3};

use super::common::*;

fn crystal(shape: Shape, block: Block, place: Vec3) -> Thing {
    Thing::new(shape, Matter::Optic(Optic::Crystal(block)), place)
}

/// Direction of the axis of calcite, 44.6 degrees from the normal of its natural faces.
fn natural() -> Vec3 {
    let angle = 44.6_f32.to_radians();
    vec3(libm::sinf(angle), 0.0, libm::cosf(angle))
}

/// A thin bright line under a block of calcite is seen twice. The second picture lies where the
/// formula says, is as bright as the first one, and has its field at right angles to it.
#[test]
fn calcite_shows_two_pictures() {
    let gpu = gpu();
    let thick = 0.5_f32;
    let half = 0.004;
    let block = Block::clear(Crystal::Calcite, natural());
    let line = Thing::new(
        Shape::Sheet([half, 1.0]),
        lamp(Colours::Even, 1.0),
        vec3(0.0, 0.0, -0.01),
    );
    let scene = Scene {
        things: vec![
            crystal(
                Shape::block(vec3(1.0, 1.0, 0.5 * thick)),
                block,
                Vec3::Z * 0.5 * thick,
            ),
            line,
        ],
        ..Default::default()
    };
    let far = 200.0;
    let eye = Eye {
        height: 0.016 / far,
        ..Eye::looking(vec3(0.0, 0.0, far), Vec3::ZERO, 0.1)
    };
    let view = View {
        eye,
        size: [160, 16],
        passes: 256,
        ..View::narrow(eye)
    };
    // Where light is, as the sum over the columns on each side of the middle between both pictures.
    let index = Crystal::Calcite.index(550.0);
    let ways = enter(1.0, index, natural().as_dvec3(), DVec3::Z, DVec3::NEG_Z).ways;
    let right = f64::from(thick) * (ways[1].x / ways[1].z).abs();
    let look = |view: &View| {
        let film = trace(&gpu, &scene, view);
        let mut sums = [[0.0_f64; 2]; 2];
        for (pixel, xyz) in film.iter().enumerate() {
            let x = ((pixel % 160) as f64 + 0.5) / 160.0 * 0.16 - 0.08;
            let side = usize::from(x.abs() > 0.5 * right);
            sums[side][0] += f64::from(xyz[1]);
            sums[side][1] += f64::from(xyz[1]) * x;
        }
        sums
    };
    let [first, second] = look(&view);
    let all = first[0] + second[0];
    let (place, other) = (first[1] / first[0], second[1] / second[0]);
    println!(
        "pictures at {place:.5} and {other:.5}, should be 0 and {right:.5} away; {:.4} of the light \
         in the first",
        first[0] / all
    );
    assert!(place.abs() < 3e-4);
    assert!((other.abs() - right).abs() < 6e-4);
    assert!((first[0] / all - 0.5).abs() < 0.02);
    // The axis lies in the plane of `x`, so the ordinary field goes along `y`.
    let [first, second] = look(&view.through(0.0));
    let across = first[0] / second[0];
    let [first, second] = look(&view.through(FRAC_PI_2));
    let along = second[0] / first[0];
    println!("behind a filter, {across:.1e} and {along:.1e} of the wrong picture are left");
    assert!(across < 1e-4 && along < 1e-4);
}

/// Seen at an angle, through a block and out of it again, light is as strong as the formulas say.
#[test]
fn a_block_lets_the_right_light_through() {
    let gpu = gpu();
    for (axis, degrees, even) in [
        (vec3(0.0, 0.0, 1.0), 0.0_f32, false),
        (natural(), 50.0, false),
        (vec3(0.3, 0.8, 0.5).normalize(), 70.0, false),
        (vec3(0.3, 0.8, 0.5).normalize(), 70.0, true),
    ] {
        let index = Crystal::Calcite.index(if even { 560.0 } else { 550.0 });
        let block = Block {
            even,
            ..Block::clear(Crystal::Calcite, axis)
        };
        let angle = degrees.to_radians();
        let toward = vec3(libm::sinf(angle), 0.0, libm::cosf(angle));
        // What the block reflects is black, and all light from below arrives.
        let scene = |things: Vec<Thing>| Scene {
            things: [
                things,
                vec![Thing::new(
                    Shape::Sheet([200.0, 200.0]),
                    lamp(Colours::Even, 1.0),
                    Vec3::NEG_Z,
                )],
            ]
            .concat(),
            ..Default::default()
        };
        let slab = crystal(Shape::block(vec3(50.0, 50.0, 0.1)), block, Vec3::ZERO);
        let view = View {
            size: [32, 32],
            passes: 128,
            ..View::narrow(Eye::looking(3.0 * toward, Vec3::ZERO, 0.1))
        };
        let one = seen(&gpu, &scene(Vec::new()), &view);
        for (name, filter) in [("across", FRAC_PI_2), ("within", 0.0)] {
            let found = seen(&gpu, &scene(vec![slab.clone()]), &view.through(filter)) / one;
            let part = usize::from(name == "within");
            let right =
                0.5 * slab_through(index, axis.as_dvec3(), -toward.as_dvec3(), part, [1.0; 2]);
            println!("{degrees} degrees, {name}: {found:.5}, should be {right:.5}");
            assert!((found - right).abs() < 3e-3);
        }
    }
}

/// Part of the light that gets through a slab across `z`, for a field across (0) or within the plane of
/// the light, with everything that goes back and forth inside. `left_of` is what is left of both waves
/// after one way through.
fn slab_through(index: [f64; 2], axis: DVec3, along: DVec3, part: usize, left_of: [f64; 2]) -> f64 {
    let entered = enter(1.0, index, axis, DVec3::Z, along);
    // Light of both waves at the upper and at the lower face, inside.
    let mut inside = entered.through.map(|row| row[part].square());
    let mut ways = entered.ways;
    let mut sum = 0.0;
    for round in 0..40 {
        let normal = if round % 2 == 0 {
            DVec3::NEG_Z
        } else {
            DVec3::Z
        };
        let mut next = [0.0; 2];
        let mut next_ways = ways;
        for (which, wave) in [Wave::Ordinary, Wave::Other].into_iter().enumerate() {
            inside[which] *= left_of[which];
            let left = leave(1.0, index, axis, normal, wave, ways[which]);
            if round % 2 == 0 {
                let through = left.through.map(|part| part.square());
                sum += inside[which] * (through[0] + through[1]);
            }
            for (next, part) in next.iter_mut().zip(left.reflected) {
                *next += inside[which] * part;
            }
            next_ways = left.ways;
        }
        (inside, ways) = (next, next_ways);
    }
    sum
}

/// Tourmaline swallows light with its field across the axis, so a slab of it is a polariser.
#[test]
fn tourmaline_lets_one_field_through() {
    let gpu = gpu();
    let index = Crystal::Tourmaline.index(550.0);
    let block = Block {
        crystal: Crystal::Tourmaline,
        axis: Vec3::Y,
        tints: [[0.05; 3], [0.8; 3]],
        depth: 0.2,
        even: false,
    };
    let lamp = sheet(5.0, Vec3::NEG_Z, Vec3::Z, lamp(Colours::Even, 1.0));
    let slab = crystal(Shape::block(vec3(2.0, 2.0, 0.1)), block, Vec3::ZERO);
    let view = View {
        size: [64, 64],
        passes: 64,
        ..View::narrow(Eye::looking(Vec3::Z * 3.0, Vec3::ZERO, 0.1))
    };
    let scene = |things| Scene {
        things,
        ..Default::default()
    };
    let one = seen(&gpu, &scene(vec![lamp.clone()]), &view);
    for (name, filter, field) in [("across", 0.0, 0), ("along", FRAC_PI_2, 1)] {
        let found = seen(
            &gpu,
            &scene(vec![slab.clone(), lamp.clone()]),
            &view.through(filter),
        ) / one;
        // The side of the frame at a right angle is any, so take the one with the axis along it.
        let sides =
            [0, 1].map(|part| slab_through(index, DVec3::Y, DVec3::NEG_Z, part, [0.05, 0.8]));
        let right = 0.5
            * if field == 0 {
                sides[0].min(sides[1])
            } else {
                sides[0].max(sides[1])
            };
        println!("field {name} the axis: {found:.5}, should be {right:.5}");
        assert!((found - right).abs() < 2e-3);
    }
}

/// Crystals that absorb nothing can't be seen under an even sky, from any side and with any polariser
/// in front of them.
#[test]
fn crystals_lose_and_make_no_light() {
    let gpu = gpu();
    let sky = Scene {
        sky: Sky::Even(1.0),
        ..Default::default()
    };
    let view = View {
        settings: ferron_photons::volume::tracer::TraceSettings {
            bounces: 200,
            ..plain()
        },
        ..View::wide(Eye::looking(vec3(0.3, 0.9, 3.0), Vec3::ZERO, 0.6), 48, 256)
    };
    for (name, shape, block, view) in [
        (
            "ball of calcite",
            Shape::Ball(0.8),
            Block::clear(Crystal::Calcite, natural()),
            view,
        ),
        (
            "block of calcite, behind a filter",
            Shape::block(vec3(0.6, 0.5, 0.4)),
            Block::clear(Crystal::Calcite, natural()),
            view.through(0.4),
        ),
        (
            "ball of calcite that bends all colours alike",
            Shape::Ball(0.8),
            Block {
                even: true,
                ..Block::clear(Crystal::Calcite, natural())
            },
            view.through(1.1),
        ),
        (
            "prism of quartz",
            Shape::bar(6, 0.5, 0.8),
            Block::clear(Crystal::Quartz, Vec3::Y),
            view,
        ),
    ] {
        let one = seen(&gpu, &sky, &view);
        let scene = Scene {
            things: vec![crystal(shape, block, Vec3::ZERO)],
            ..sky.clone()
        };
        let found = seen(&gpu, &scene, &view) / one;
        println!("{name}: {found:.5} of the light");
        assert!((found - 1.0).abs() < 0.003, "{name}: {found}");
    }
}

/// All ways to join paths agree in a room with calcite and tourmaline between a lamp and the floor.
#[test]
fn every_way_to_join_paths_finds_the_light_of_crystals() {
    let gpu = gpu();
    let tourmaline = Block {
        crystal: Crystal::Tourmaline,
        axis: Vec3::Y,
        tints: [[0.1, 0.3, 0.1], [0.7, 0.8, 0.5]],
        depth: 0.2,
        even: false,
    };
    let sheet_of_film = Thing::new(
        Shape::Sheet([0.3, 0.3]),
        Matter::Optic(Optic::Polariser(Polariser::FILM)),
        vec3(-0.4, 1.0, 0.3),
    )
    .turned(Quat::from_rotation_x(FRAC_PI_2) * Quat::from_rotation_z(0.6));
    let scene = Scene {
        things: vec![
            crystal(
                Shape::block(vec3(0.35, 0.3, 0.3)),
                Block::clear(Crystal::Calcite, vec3(0.5, 0.6, 0.4)),
                vec3(-0.4, 0.4, 0.3),
            ),
            crystal(Shape::bar(6, 0.2, 0.3), tourmaline, vec3(0.4, 0.35, 0.5)),
            sheet_of_film,
            sheet(1.2, Vec3::ZERO, Vec3::Y, matte([0.7; 3])),
            sheet(1.2, vec3(0.0, 1.2, -1.2), Vec3::Z, matte([0.6; 3])),
            sheet(
                0.6,
                vec3(0.0, 2.2, 0.2),
                Vec3::NEG_Y,
                lamp(Colours::Even, 4.0),
            ),
        ],
        ..Default::default()
    };
    let eye = Eye::looking(vec3(0.0, 1.6, 3.0), vec3(0.0, 0.3, 0.2), 0.6);
    compare_ways(&gpu, &scene, &View::wide(eye, 48, 48));
}
