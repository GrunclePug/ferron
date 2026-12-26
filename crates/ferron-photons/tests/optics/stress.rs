//! Stress in clear plastic between polarisers.

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};
use std::f64::consts::{PI, TAU};

use ferron_photons::volume::optics::stress::POLYCARBONATE;
use ferron_photons::volume::optics::{Load, Optic, Polariser, StressMap, Stressed};
use ferron_photons::volume::presets::matte;
use ferron_photons::volume::scene::{Colours, Eye, Matter, Scene, Sky, Thing};
use ferron_photons::volume::shape::{Piece, Shape};
use ferron_photons::volume::spectrum::Glass;
use glam::{Quat, Vec3, vec3};

use super::common::*;

const RADIUS: f32 = 0.4;
const THICK: f32 = 0.05;

fn plastic(load: Load) -> Matter {
    Matter::Optic(Optic::Stressed(Stressed {
        glass: Glass::Ideal,
        coefficient: POLYCARBONATE,
        load,
    }))
}

/// A disc across `z`.
fn disc(force: f32) -> Thing {
    let flat = |at: f32, up: bool| Piece::Flat {
        at,
        from: 0.0,
        to: RADIUS,
        up,
    };
    let side = Piece::Side {
        low: -0.5 * THICK,
        high: 0.5 * THICK,
        square: [RADIUS * RADIUS, 0.0, 0.0],
        outer: true,
    };
    let shape = Shape::Turned(vec![
        side,
        flat(-0.5 * THICK, false),
        flat(0.5 * THICK, true),
    ]);
    let load = Load::Disc {
        radius: RADIUS,
        force,
    };
    Thing::new(shape, plastic(load), Vec3::ZERO).turned(Quat::from_rotation_x(FRAC_PI_2))
}

fn between_sheets(thing: Vec<Thing>, angle: f32) -> Scene {
    let perfect = Optic::Polariser(Polariser::PERFECT);
    let mut things = vec![
        sheet(1.0, Vec3::NEG_Z, Vec3::Z, lamp(Colours::Even, 1.0)),
        turned_sheet(-0.5, angle, perfect),
        turned_sheet(0.5, angle + FRAC_PI_2, perfect),
    ];
    things.extend(thing);
    Scene {
        things,
        ..Default::default()
    }
}

/// The fringes of a disc that is pressed from both sides. In its middle, the light of both parts is
/// `4 force coefficient / (pi radius wavelength)` waves apart for each metre of thickness.
#[test]
fn a_pressed_disc_has_the_fringes_of_its_formula() {
    let gpu = gpu();
    let look = |x: f32, y: f32| {
        let to = vec3(x, y, 0.0);
        View {
            eye: Eye {
                height: 0.0005,
                ..Eye::looking(to + Vec3::Z * 2.0, to, 0.1)
            },
            passes: 64,
            ..View::narrow(Eye::looking(Vec3::Z, Vec3::ZERO, 0.1))
        }
    };
    let nothing = Scene {
        things: between_sheets(Vec::new(), 0.0).things[..1].to_vec(),
        ..Default::default()
    };
    let one = seen(&gpu, &nothing, &look(0.0, 0.0));
    // Of one wave of green light.
    let unit = PI * f64::from(RADIUS) * 550e-9 / (4.0 * f64::from(POLYCARBONATE.abs() * THICK));
    let faces = 0.04_f64;
    for (waves, x, y, angle) in [
        (0.0, 0.0, 0.0, FRAC_PI_4),
        (0.5, 0.0, 0.0, FRAC_PI_4),
        (1.0, 0.0, 0.0, FRAC_PI_4),
        (2.5, 0.0, 0.0, FRAC_PI_4),
        (2.0, 0.1, 0.15, 0.0),
        (2.0, 0.1, 0.15, 0.5),
        (1.0, 0.2, -0.1, 0.0),
    ] {
        let force = waves * unit;
        let found = seen(
            &gpu,
            &between_sheets(vec![disc(force as f32)], angle),
            &look(x, y),
        ) / one;
        let load = Load::Disc {
            radius: RADIUS,
            force: force as f32,
        };
        let [along, up, between] = load.at(x.into(), y.into());
        let apart = libm::hypot(along - up, 2.0 * between);
        let main = 0.5 * libm::atan2(2.0 * between, along - up);
        let lean = square(libm::sin(2.0 * (main - f64::from(angle))));
        let right = over_white(|nanometres| {
            let delay = TAU * apart * f64::from(POLYCARBONATE * THICK) / (nanometres * 1e-9);
            // Light that both faces reflect goes through three times.
            let once = |times: f64| square(libm::sin(0.5 * times * delay));
            0.5 * lean * square(1.0 - faces) * (once(1.0) + faces * faces * once(3.0))
        });
        println!(
            "{waves} waves at ({x}, {y}), turned by {angle:.2}: {found:.5}, should be {right:.5}"
        );
        assert!((found - right).abs() < 1.5e-3, "{found} {right}");
    }
}

/// Without polarisers, stress can't be seen.
#[test]
fn stress_alone_changes_nothing() {
    let gpu = gpu();
    let eye = Eye::looking(vec3(0.3, 0.2, 2.0), Vec3::ZERO, 0.5);
    let view = View::wide(eye, 48, 16);
    let scene = |force| Scene {
        things: vec![disc(force)],
        sky: Sky::Even(1.0),
        ..Default::default()
    };
    let films = [0.0, 1e6].map(|force| trace(&gpu, &scene(force), &view));
    let apart =
        |(a, b): (&[f32; 3], &[f32; 3])| (0..3).map(|i| (a[i] - b[i]).abs()).fold(0.0, f32::max);
    let worst = films[0]
        .iter()
        .zip(&films[1])
        .map(apart)
        .fold(0.0, f32::max);
    println!(
        "largest difference {worst:.1e}, light {:.4}",
        mean(&films[1])
    );
    assert!(worst < 1e-3);
    assert!((mean(&films[1]) - 1.0).abs() < 0.01);
}

/// A lamp behind a polariser lights a wall through a ruler and a second polariser.
#[test]
fn every_way_to_join_paths_finds_the_fringes() {
    let gpu = gpu();
    let perfect = |angle: f32, z: f32| {
        let optic = Matter::Optic(Optic::Polariser(Polariser::PERFECT));
        Thing::new(Shape::Sheet([0.5, 0.5]), optic, vec3(0.0, 0.8, z))
            .turned(Quat::from_rotation_z(angle))
    };
    let map = StressMap::frozen([0.4, 0.3], [64, 48], 2.0, 3e5, 3);
    let ruler = Thing::new(
        Shape::block(vec3(0.4, 0.3, 0.02)),
        plastic(Load::Map(0, 1.0)),
        vec3(0.0, 0.8, 0.0),
    );
    let scene = Scene {
        things: vec![
            sheet(
                1.0,
                vec3(0.0, 0.8, 0.6),
                Vec3::NEG_Z,
                lamp(Colours::Even, 2.0),
            ),
            perfect(0.4, 0.3),
            ruler,
            perfect(0.4 + FRAC_PI_2, -0.3),
            sheet(1.5, vec3(0.0, 0.8, -0.9), Vec3::Z, matte([0.8; 3])),
        ],
        ..Default::default()
    };
    let eye = Eye::looking(vec3(1.6, 1.0, -0.2), vec3(0.0, 0.8, -0.8), 0.6);
    compare_ways_with(&gpu, &scene, &View::wide(eye, 64, 64), &[map]);
}
