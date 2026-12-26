//! Ice in the air.

use ferron_photons::volume::optics::{Crystals, Ice};
use ferron_photons::volume::presets::matte;
use ferron_photons::volume::scene::{Colours, Eye, Haze, Matter, Scene, Sky, Sun, Thing, Toward};
use ferron_photons::volume::shape::Shape;
use glam::{Vec3, vec3};

use super::common::*;

fn ice(shape: Shape, scatter: f32, place: Vec3) -> Thing {
    let toward = Toward::Ice(Ice {
        kinds: [Crystals::PLATES, Crystals::COLUMNS, Crystals::TUMBLING],
    });
    Thing::new(shape, Matter::Cloud(Haze { scatter, toward }), place)
}

/// Ice that takes no light away looks like the sky around it.
#[test]
fn ice_loses_no_light() {
    let gpu = gpu();
    let view = View {
        size: [64, 64],
        passes: 32,
        ..View::narrow(Eye::looking(Vec3::Z * 3.0, Vec3::ZERO, 0.1))
    };
    let scene = |things| Scene {
        things,
        sky: Sky::Even(1.0),
        ..Default::default()
    };
    let one = seen(&gpu, &scene(Vec::new()), &view);
    let found = seen(
        &gpu,
        &scene(vec![ice(Shape::Ball(1.0), 1.0, Vec3::ZERO)]),
        &view,
    ) / one;
    println!("{found:.5} of the light");
    assert!((found - 1.0).abs() < 2e-3);
}

/// All ways to join paths agree for the light of the Sun that ice turns.
#[test]
fn every_way_to_join_paths_finds_the_light_from_ice() {
    let gpu = gpu();
    let scene = Scene {
        things: vec![
            ice(Shape::block(vec3(1.0, 0.8, 0.8)), 0.6, Vec3::Y),
            sheet(3.0, Vec3::ZERO, Vec3::Y, matte([0.6; 3])),
        ],
        sun: Some(Sun {
            toward: vec3(0.3, 0.5, -1.0),
            colours: Colours::Glow(5800.0),
            strength: 3.0,
            radius: 0.2666,
        }),
        ..Default::default()
    };
    let eye = Eye::looking(vec3(0.2, 1.4, 3.6), vec3(0.0, 0.8, 0.0), 0.7);
    // Large pictures, because each pass follows light through more crystals first.
    let view = View {
        part: 32,
        ..View::wide(eye, 96, 12)
    };
    compare_ways(&gpu, &scene, &view);
}
