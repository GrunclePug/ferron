//! Clouds of small drops.

use ferron_photons::volume::optics::Mist;
use ferron_photons::volume::presets::matte;
use ferron_photons::volume::scene::{Colours, Eye, Haze, Matter, Scene, Sky, Sun, Thing, Toward};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::spectrum::Glass;
use ferron_photons::volume::tracer::TraceSettings;
use glam::{Vec3, vec3};

use super::common::*;

fn cloud(shape: Shape, scatter: f32, mist: Mist, place: Vec3) -> Thing {
    let toward = Toward::Small(mist);
    Thing::new(shape, Matter::Cloud(Haze { scatter, toward }), place)
}

/// A flat cloud in the sun is as bright at each angle as the waves say, also behind a filter. Only light
/// that is turned once counts here.
#[test]
fn clouds_shine_as_the_waves_say() {
    const THICK: f64 = 0.5;
    let gpu = gpu();
    let mist = Mist {
        radius: 6.0,
        spread: 0.06,
    };
    let view = View {
        size: [64, 64],
        passes: 32,
        settings: TraceSettings {
            bounces: 2,
            ..plain()
        },
        ..View::narrow(Eye::looking(Vec3::Z * 3.0, Vec3::ZERO, 0.1))
    };
    let white = Scene {
        sky: Sky::Even(1.0),
        ..Default::default()
    };
    let one = seen(&gpu, &white, &view);
    let mut worst = 0.0_f64;
    // The angle that light turns by from the Sun to the eye.
    for degrees in [4.0_f64, 60.0, 120.0, 141.0, 179.0] {
        let turned = degrees.to_radians();
        let toward = vec3(0.0, libm::sin(turned) as f32, -libm::cos(turned) as f32);
        let scene = Scene {
            things: vec![cloud(
                Shape::block(vec3(30.0, 30.0, 0.5)),
                THICK as f32,
                mist,
                Vec3::ZERO,
            )],
            sun: Some(Sun {
                toward,
                radius: 0.2666,
                colours: Colours::Even,
                strength: 1.0,
            }),
            ..Default::default()
        };
        // What is left of the light on its ways to a place in the cloud and from there to the eye, summed
        // over all depths. The way from the Sun is so much longer than the cloud is thick.
        let longer = 1.0 / libm::cos(turned).abs();
        let left = if degrees < 90.0 {
            (libm::exp(-THICK) - libm::exp(-THICK * longer)) / (longer - 1.0)
        } else {
            (1.0 - libm::exp(-THICK * (1.0 + longer))) / (1.0 + longer)
        };
        let light = |part: fn([f64; 4]) -> f64| {
            let steps = xyz_of_steps(24, |length| part(mist.turns(length, &[turned])[0]));
            left * steps[1]
        };
        // The side of the picture is across the plane of the Sun and the eye.
        for (name, view, right) in [
            ("all", view, light(|[all, ..]| all)),
            (
                "across",
                view.through(0.0),
                light(|[all, q, ..]| all * 0.5 * (1.0 + q)),
            ),
        ] {
            let found = seen(&gpu, &scene, &view) / one;
            println!("{degrees} degrees, {name}: {found:.4e}, should be {right:.4e}");
            worst = worst.max((found / right - 1.0).abs());
        }
    }
    println!("off by {worst:.4} at most");
    assert!(worst < 0.03);
}

/// A cloud that takes no light away looks like the sky around it.
#[test]
fn clouds_lose_no_light() {
    let gpu = gpu();
    let view = View {
        size: [64, 64],
        passes: 32,
        polarised: true,
        settings: TraceSettings {
            bounces: 64,
            ..plain()
        },
        ..View::narrow(Eye::looking(Vec3::Z * 3.0, Vec3::ZERO, 0.1))
    };
    let scene = |things| Scene {
        things,
        sky: Sky::Even(1.0),
        ..Default::default()
    };
    let one = seen(&gpu, &scene(Vec::new()), &view);
    for (radius, scatter) in [(1.0, 2.0), (8.0, 1.0), (60.0, 3.0)] {
        let mist = Mist {
            radius,
            spread: 0.1,
        };
        let ball = cloud(Shape::Ball(1.0), scatter, mist, Vec3::ZERO);
        let found = seen(&gpu, &scene(vec![ball]), &view) / one;
        println!("drops of {radius} micrometres: {found:.5} of the light");
        assert!((found - 1.0).abs() < 2e-3);
    }
}

/// All ways to join paths agree in fog, where light keeps some of its polarisation from drop to drop.
#[test]
fn every_way_to_join_paths_finds_the_light_in_fog() {
    let gpu = gpu();
    let scene = Scene {
        things: vec![
            cloud(
                Shape::block(vec3(1.4, 1.0, 1.0)),
                0.8,
                Mist {
                    radius: 0.6,
                    spread: 0.1,
                },
                vec3(0.0, 1.0, 0.0),
            ),
            Thing::new(
                Shape::Ball(0.4),
                Matter::Glass {
                    glass: Glass::Crown,
                    tint: [1.0; 3],
                    depth: 1.0,
                    haze: Haze::NONE,
                },
                vec3(0.3, 0.8, 0.2),
            ),
            sheet(1.5, Vec3::ZERO, Vec3::Y, matte([0.5; 3])),
            sheet(
                0.3,
                vec3(-0.9, 1.9, 0.0),
                vec3(0.7, -1.0, 0.0),
                lamp(Colours::Even, 8.0),
            ),
        ],
        ..Default::default()
    };
    let eye = Eye::looking(vec3(0.3, 1.6, 3.4), vec3(0.0, 0.8, 0.0), 0.7);
    let view = View::wide(eye, 48, 48).through(0.4);
    compare_ways(&gpu, &scene, &view);
}
