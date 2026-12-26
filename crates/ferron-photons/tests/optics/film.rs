//! Thin films.

use ferron_photons::volume::optics::{Base, Film, FilmMap, Index, Layer, Optic};
use ferron_photons::volume::presets::{clear, matte};
use ferron_photons::volume::scene::{Colours, Eye, Matter, Scene, Sky, Thing};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::spectrum::{Glass, Metal};
use ferron_photons::volume::tracer::TraceSettings;
use glam::{Vec3, vec3};

use super::common::*;

const SKY: Scene = Scene {
    things: Vec::new(),
    sun: None,
    sky: Sky::Even(1.0),
    air: ferron_photons::volume::scene::Haze::NONE,
    mass: None,
};

/// The colours of a film of soap water in air, over its thickness and the angle: Newton's scale. The
/// film is a sheet whose thickness grows from left to right, in front of a black wall and under an even
/// sky. What it reflects is compared with the exact formula, integrated over the spectrum.
#[test]
fn a_film_has_the_colours_of_newtons_scale() {
    const MOST: f32 = 1500.0;
    const COLUMNS: usize = 32;
    let gpu = gpu();
    // Two numbers are enough for a slope. The middles of its cells are a quarter from the edges.
    let map = FilmMap {
        size: [2, 1],
        factors: vec![0.25 * MOST, 0.75 * MOST],
    };
    for degrees in [0.0_f32, 45.0, 75.0] {
        let angle = degrees.to_radians();
        let toward = vec3(0.0, libm::sinf(angle), libm::cosf(angle));
        // Half of the picture is wider than the part of the slope between the two middles.
        let film = Thing::new(
            Shape::Sheet([1.0, 6.0]),
            Matter::Optic(Optic::Skin(Film::soap(0))),
            Vec3::ZERO,
        );
        let wall = sheet(0.6, -3.0 * toward, toward, matte([0.0; 3]));
        let scene = Scene {
            things: vec![film, wall],
            ..SKY
        };
        // From so far away that all rays have nearly the same angle.
        let far = 400.0;
        let eye = Eye {
            height: 1.0 / far,
            ..Eye::looking(toward * far, Vec3::ZERO, 0.1)
        };
        let view = View {
            eye,
            size: [2 * COLUMNS as u32; 2],
            settings: TraceSettings {
                bounces: 2,
                ..plain()
            },
            passes: 256,
            ..View::narrow(eye)
        };
        let film = trace_films(&gpu, &scene, &view, std::slice::from_ref(&map));
        let one = trace(
            &gpu,
            &SKY,
            &View {
                settings: plain(),
                ..view
            },
        );
        let one: Vec<f64> = (0..3)
            .map(|i| one.iter().map(|xyz| f64::from(xyz[i])).sum::<f64>() / one.len() as f64)
            .collect();
        let white = xyz_of(|_| 1.0);
        let soap = Film::one(Index::Glass(Glass::Water), 1.0);
        let mut worst = 0.0_f64;
        for column in 0..COLUMNS {
            let x = (column as f64 + 0.5) / COLUMNS as f64 - 0.5;
            let thick = f64::from(MOST) * (0.5 + 0.5 * x);
            let right = xyz_of(|length| {
                let coat = soap.at(length, 1.0, 1.0.into(), libm::cos(angle.into()), thick);
                coat.reflection().whole
            });
            let found: Vec<f64> = (0..3)
                .map(|i| {
                    let pairs = film.chunks(2).skip(column).step_by(COLUMNS);
                    let sum: f64 = pairs.flatten().map(|xyz| f64::from(xyz[i])).sum();
                    sum / (4 * COLUMNS) as f64 / one[i] * white[i]
                })
                .collect();
            let off = (0..3)
                .map(|i| (found[i] - right[i]).abs())
                .fold(0.0, f64::max);
            worst = worst.max(off);
            if column % 8 == 0 {
                println!("{degrees} degrees, {thick:.0} nm: {found:.4?}, should be {right:.4?}");
            }
        }
        println!("{degrees} degrees: largest difference {worst:.4}");
        assert!(worst < 0.01, "{degrees}: {worst}");
    }
}

/// A quarter of a wave on both faces of a lens lets more light through.
#[test]
fn a_coated_pane_is_clearer() {
    let gpu = gpu();
    let pane = |matter| Scene {
        things: vec![
            Thing::new(Shape::block(vec3(1.0, 1.0, 0.1)), matter, Vec3::ZERO),
            sheet(3.0, Vec3::NEG_Z * 2.0, Vec3::Z, lamp(Colours::Even, 1.0)),
        ],
        ..Default::default()
    };
    let view = View {
        passes: 1024,
        ..View::narrow(Eye::looking(Vec3::Z * 3.0, Vec3::ZERO, 0.1))
    };
    let nothing = Scene {
        things: pane(matte([0.0; 3])).things[1..].to_vec(),
        ..Default::default()
    };
    let one = seen(&gpu, &nothing, &view);
    let coat = Film::clear_coat(550.0);
    let coated = Matter::Optic(Optic::Coated(Base::Glass(Glass::Crown), coat));
    let index = |length| Glass::Crown.index(length);
    // Two faces with all that goes back and forth between them.
    let both = |r: f64| (1.0 - r) / (1.0 + r);
    let bare = over_white(|length| {
        let r = (index(length) - 1.0) / (index(length) + 1.0);
        both(r * r)
    });
    let clear_face = over_white(|length| {
        both(
            coat.at(length, 1.0, index(length).into(), 1.0, 1.0)
                .reflected[0]
                .square(),
        )
    });
    for (name, matter, right) in [
        ("bare", clear(Glass::Crown), bare),
        ("coated", coated, clear_face),
    ] {
        let found = seen(&gpu, &pane(matter), &view) / one;
        println!("{name}: {found:.4} of the light gets through, should be {right:.4}");
        assert!((found - right).abs() < 3e-3);
    }
}

const GREEN: Film = Film::pairs(
    Layer {
        index: Index::Even(1.56, 0.0),
        thickness: 88.0,
    },
    Layer {
        index: Index::Even(1.70, 0.0),
        thickness: 81.0,
    },
    10,
);

/// Films that absorb nothing can't be seen under an even sky.
#[test]
fn films_lose_and_make_no_light() {
    let gpu = gpu();
    let view = View {
        settings: TraceSettings {
            bounces: 100,
            ..plain()
        },
        ..View::wide(Eye::looking(vec3(0.3, 0.9, 3.0), Vec3::ZERO, 0.6), 48, 256)
    };
    let one = seen(&gpu, &SKY, &view);
    let soap = Film::one(Index::Glass(Glass::Water), 500.0);
    let oil = Film::one(Index::Even(1.47, 0.0), 400.0);
    for (name, shape, optic) in [
        ("bubble", Shape::Ball(0.8), Optic::Skin(soap)),
        ("skin", Shape::Sheet([0.7, 0.7]), Optic::Skin(soap)),
        (
            "oil on water",
            Shape::Ball(0.8),
            Optic::Coated(Base::Glass(Glass::Water), oil),
        ),
        (
            "many layers",
            Shape::block(vec3(0.6, 0.5, 0.4)),
            Optic::Coated(Base::Glass(Glass::Crown), GREEN),
        ),
    ] {
        let scene = Scene {
            things: vec![Thing::new(shape, Matter::Optic(optic), Vec3::ZERO)],
            ..SKY
        };
        let found = seen(&gpu, &scene, &view) / one;
        println!("{name}: {found:.5} of the light");
        assert!((found - 1.0).abs() < 0.002, "{name}: {found}");
    }
}

/// All ways to join paths agree in a room with a bubble, oil on water, a coated metal and a rough beetle.
#[test]
fn every_way_to_join_paths_finds_the_light_of_films() {
    let gpu = gpu();
    let thing = |shape, optic, place| Thing::new(shape, Matter::Optic(optic), place);
    let soap = Film::one(Index::Glass(Glass::Water), 380.0);
    let oxide = Film::one(Index::Even(2.4, 0.0), 45.0);
    let scene = Scene {
        things: vec![
            thing(Shape::Ball(0.35), Optic::Skin(soap), vec3(-0.5, 0.9, 0.3)),
            thing(
                Shape::block(vec3(0.4, 0.15, 0.3)),
                Optic::Coated(
                    Base::Glass(Glass::Water),
                    Film::one(Index::Even(1.47, 0.0), 300.0),
                ),
                vec3(-0.5, 0.15, 0.5),
            ),
            thing(
                Shape::Ball(0.25),
                Optic::Coated(
                    Base::Metal {
                        metal: Metal::Silver,
                        roughness: 0.0,
                    },
                    oxide,
                ),
                vec3(0.35, 0.25, 0.7),
            ),
            thing(
                Shape::Ball(0.3),
                Optic::Coated(
                    Base::Dark {
                        index: [1.7, 0.1],
                        roughness: 0.35,
                    },
                    GREEN,
                ),
                vec3(0.6, 0.9, 0.0),
            ),
            sheet(1.2, Vec3::ZERO, Vec3::Y, matte([0.7; 3])),
            sheet(1.2, vec3(0.0, 1.2, -1.2), Vec3::Z, matte([0.6, 0.6, 0.7])),
            sheet(
                0.6,
                vec3(0.0, 2.2, 0.2),
                Vec3::NEG_Y,
                lamp(Colours::Even, 4.0),
            ),
        ],
        ..Default::default()
    };
    let eye = Eye::looking(vec3(0.0, 1.0, 3.6), vec3(0.0, 0.6, 0.0), 0.7);
    compare_ways(&gpu, &scene, &View::wide(eye, 64, 48));
}

/// A rough surface reads what its film reflects from a table over thickness and angle. That is the light
/// of the same surface with an even film as thick as the map says at that place.
#[test]
fn a_rough_surface_knows_the_thickness_at_each_place() {
    let gpu = gpu();
    let map = FilmMap {
        size: [2, 1],
        factors: vec![1.0, 1.4],
    };
    let sky = Sky::Day {
        low: [0.2; 3],
        high: [1.0; 3],
    };
    let wing = |film| {
        let base = Base::Dark {
            index: [1.6, 0.3],
            roughness: 0.25,
        };
        let optic = Matter::Optic(Optic::Coated(base, film));
        Scene {
            things: vec![Thing::new(
                Shape::block(vec3(1.0, 0.1, 1.0)),
                optic,
                Vec3::ZERO,
            )],
            sky,
            ..SKY
        }
    };
    let mut worst = 0.0_f64;
    for x in [-0.65_f32, -0.3, 0.013, 0.34, 0.69] {
        // The map covers the ball around the block.
        let factor = 1.0 + 0.4 * (x / 2.01_f32.sqrt() + 0.5);
        let place = vec3(x, 0.1, 0.0);
        let view = View::narrow(Eye::looking(place + vec3(0.0, 1.0, 0.7), place, 0.1));
        let varied = Film {
            map: Some(0),
            ..GREEN
        };
        let mut even = GREEN;
        for layer in &mut even.layers {
            layer.thickness *= factor;
        }
        let maps = std::slice::from_ref(&map);
        let films = [
            trace_films(&gpu, &wing(varied), &view, maps),
            trace(&gpu, &wing(even), &view),
        ];
        let [found, right] = films.map(|film| {
            [0, 1, 2]
                .map(|i| film.iter().map(|xyz| f64::from(xyz[i])).sum::<f64>() / film.len() as f64)
        });
        let off = (0..3).map(|i| (found[i] - right[i]).abs() / right[1]);
        let off = off.fold(0.0, f64::max);
        println!("{factor:.3} times as thick: {found:.4?}, should be {right:.4?}");
        worst = worst.max(off);
    }
    println!("off by at most {worst:.5} of the brightness");
    assert!(worst < 0.01, "{worst}");
}
