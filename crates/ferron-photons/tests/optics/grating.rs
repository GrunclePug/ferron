//! Discs with music and other gratings.

use ferron_photons::volume::optics::grating::Tracks;
use ferron_photons::volume::optics::{Grating, Grooves, Optic};
use ferron_photons::volume::presets::matte;
use ferron_photons::volume::scene::{Colours, Eye, Matter, Scene, Sky, Thing};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::spectrum::Metal;
use glam::{Quat, Vec3, vec3};

use super::common::*;

/// Grooves along `y`, without a cover.
fn straight(grooves: Grooves) -> Grating {
    Grating {
        grooves,
        tracks: Tracks::Straight(Vec3::Y),
        metal: Metal::Silver,
        cover: 1.0,
    }
}

/// Part of light that silver reflects from above.
fn silver(nanometres: f64, front: f64) -> f64 {
    let [n, k] = Metal::Silver.index().map(|part| part.at(nanometres));
    (square(front - n) + square(k)) / (square(front + n) + square(k))
}

/// Seen from straight above, a lamp at an angle shows only in the colours whose orders lead there, and
/// as strong as those orders are.
#[test]
fn each_colour_goes_where_the_grating_equation_says() {
    let gpu = gpu();
    let grooves = Grating::CD.grooves;
    let spacing = f64::from(grooves.spacing);
    let eye = Eye {
        height: 0.0005,
        ..Eye::looking(Vec3::Z * 2.0, Vec3::ZERO, 0.1)
    };
    let view = View {
        size: [16, 16],
        passes: 1024,
        ..View::narrow(eye)
    };
    let white = Scene {
        sky: Sky::Even(1.0),
        ..Default::default()
    };
    let one = trace(
        &gpu,
        &white,
        &View {
            passes: 256,
            ..view
        },
    );
    let total = |film: &Film| {
        let mut sum = [0.0; 3];
        for xyz in film {
            for i in 0..3 {
                sum[i] += f64::from(xyz[i]);
            }
        }
        sum
    };
    let (one, unit) = (total(&one), xyz_of(|_| 1.0));
    let disc = Thing::new(
        Shape::Sheet([0.5, 0.5]),
        Matter::Optic(Optic::Grating(straight(grooves))),
        Vec3::ZERO,
    );
    // Sines of the angles to both ends of the lamp.
    for ends in [[0.30, 0.36], [0.55, 0.65], [0.78, 0.88]] {
        let [low, high] = ends.map(|sine: f64| 2.0 * sine / libm::sqrt(1.0 - sine * sine));
        let place = vec3((0.5 * (low + high)) as f32, 0.0, 2.0);
        let half = [(0.5 * (high - low)) as f32, 0.5];
        let strip = Thing::new(Shape::Sheet(half), lamp(Colours::Even, 1.0), place)
            .turned(Quat::from_rotation_x(std::f32::consts::PI));
        let scene = Scene {
            things: vec![disc.clone(), strip],
            ..Default::default()
        };
        let found = total(&trace(&gpu, &scene, &view));
        let found: Vec<f64> = (0..3).map(|i| found[i] / one[i] * unit[i]).collect();
        let right = xyz_of_steps(400, |nanometres| {
            let orders = grooves.orders(spacing / nanometres, 0.0);
            let there = orders.iter().filter(|order| {
                let sine = f64::from(order.number) * nanometres / spacing;
                (ends[0]..ends[1]).contains(&sine)
            });
            let light =
                there.map(|order| 0.5 * (order.electric.square() + order.magnetic.square()));
            light.sum::<f64>() * silver(nanometres, 1.0)
        });
        println!(
            "sines from {} to {}: {found:.4?}, should be {right:.4?}",
            ends[0], ends[1]
        );
        for i in 0..3 {
            assert!((found[i] - right[i]).abs() < 4e-3);
        }
    }
}

/// All light that arrives leaves again in some order, less what the metal keeps.
#[test]
fn a_grating_gives_back_what_its_metal_does() {
    let gpu = gpu();
    let look = |toward: Vec3| View {
        size: [64, 64],
        passes: 128,
        ..View::narrow(Eye::looking(3.0 * toward.normalize(), Vec3::ZERO, 0.1))
    };
    let scene = |things| Scene {
        things,
        sky: Sky::Even(1.0),
        ..Default::default()
    };
    let flat = Grooves {
        depth: 1e-3,
        ..Grating::CD.grooves
    };
    let bare = over_white(|nanometres| silver(nanometres, 1.0));
    // Straight down through a cover, with everything that goes back and forth in it.
    let index = 1.58;
    let covered = over_white(|nanometres| {
        let (face, metal) = (
            square((index - 1.0) / (index + 1.0)),
            silver(nanometres, index),
        );
        face + square(1.0 - face) * metal / (1.0 - face * metal)
    });
    for (name, grating, toward, right) in [
        (
            "CD without cover, from above",
            straight(Grating::CD.grooves),
            Vec3::Z,
            bare,
        ),
        (
            "DVD without cover, at an angle",
            straight(Grating::DVD.grooves),
            vec3(1.0, 0.7, 1.0),
            bare,
        ),
        (
            "mirror below a cover",
            Grating {
                cover: index as f32,
                ..straight(flat)
            },
            Vec3::Z,
            covered,
        ),
    ] {
        let thing = Thing::new(
            Shape::Sheet([0.5, 0.5]),
            Matter::Optic(Optic::Grating(grating)),
            Vec3::ZERO,
        );
        let view = look(toward);
        let one = seen(&gpu, &scene(Vec::new()), &view);
        let found = seen(&gpu, &scene(vec![thing]), &view) / one;
        println!("{name}: {found:.4} of the light, should be {right:.4}");
        assert!((found - right).abs() < 6e-3);
    }
}

/// All ways to join paths agree where a disc throws the light of a lamp onto a wall.
#[test]
fn every_way_to_join_paths_finds_the_light_of_a_disc() {
    let gpu = gpu();
    let disc = |grating, place| {
        Thing::new(
            Shape::Disc(0.6, 0.1),
            Matter::Optic(Optic::Grating(grating)),
            place,
        )
        .turned(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
    };
    let scene = Scene {
        things: vec![
            disc(Grating::CD, vec3(-0.65, 0.02, 0.3)),
            disc(Grating::DVD, vec3(0.65, 0.02, 0.3)),
            sheet(1.5, vec3(0.0, 1.5, -1.0), Vec3::Z, matte([0.7; 3])),
            sheet(1.5, Vec3::ZERO, Vec3::Y, matte([0.4; 3])),
            sheet(
                0.4,
                vec3(0.0, 1.8, 0.8),
                vec3(0.0, -1.0, -0.3),
                lamp(Colours::Even, 8.0),
            ),
        ],
        ..Default::default()
    };
    let eye = Eye::looking(vec3(0.3, 1.6, 3.4), vec3(0.0, 0.6, 0.0), 0.7);
    compare_ways(&gpu, &scene, &View::wide(eye, 48, 48));
}
