//! Polarised light.

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

use ferron_photons::volume::optics::complex::Complex;
use ferron_photons::volume::optics::polar::{Surface, brewster};
use ferron_photons::volume::optics::{Crystal, FilterKind, Optic, Plate, Polariser, crystal};
use ferron_photons::volume::presets::{PresetId, clear, matte};
use ferron_photons::volume::scene::{Colours, Eye, Haze, Matter, Scene, Sky, Sun, Thing, Toward};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::spectrum::{Glass, Metal};
use ferron_photons::volume::tracer::TraceSettings;
use glam::{Vec3, Vec4, vec3};

use super::common::*;

const PERFECT: Optic = Optic::Polariser(Polariser::PERFECT);

/// Light from a large lamp behind, along `z`, through some sheets.
fn bench(sheets: Vec<Thing>, colours: Colours) -> (Scene, View) {
    let mut things = vec![sheet(1.0, Vec3::NEG_Z, Vec3::Z, lamp(colours, 1.0))];
    things.extend(sheets);
    let scene = Scene {
        things,
        ..Default::default()
    };
    let eye = Eye::looking(Vec3::Z * 2.0, Vec3::ZERO, 0.1);
    (scene, View::narrow(eye))
}

#[test]
fn two_sheets_dim_light_as_malus_says() {
    let gpu = gpu();
    let (scene, view) = bench(Vec::new(), Colours::Even);
    let one = seen(&gpu, &scene, &view);
    for degrees in [0.0_f32, 20.0, 45.0, 70.0, 90.0] {
        let angle = degrees.to_radians();
        let sheets = vec![
            turned_sheet(0.0, 0.3, PERFECT),
            turned_sheet(0.5, 0.3 + angle, PERFECT),
        ];
        let (scene, view) = bench(sheets, Colours::Even);
        let found = seen(&gpu, &scene, &view) / one;
        // The camera's own filter instead of the second sheet.
        let (scene, view) = bench(vec![turned_sheet(0.0, 0.3, PERFECT)], Colours::Even);
        let filtered = seen(&gpu, &scene, &view.through(0.3 + angle)) / one;
        let right = 0.5 * square(libm::cos(f64::from(angle)));
        println!("{degrees} degrees: {found:.5}, with a filter {filtered:.5}, by Malus {right:.5}");
        assert!((found - right).abs() < 1e-4);
        assert!((filtered - right).abs() < 1e-4);
    }
    // A third sheet between two crossed ones lets light through again.
    let sheets = [0.0, FRAC_PI_4, FRAC_PI_2].into_iter().zip([0.0, 0.4, 0.8]);
    let sheets = sheets.map(|(angle, z)| turned_sheet(z, angle, PERFECT));
    let (scene, view) = bench(sheets.collect(), Colours::Even);
    let found = seen(&gpu, &scene, &view) / one;
    println!("three sheets: {found:.5}, should be 0.125");
    assert!((found - 0.125).abs() < 1e-4);
}

/// Real film has faces that reflect, and stops neither all of the wrong light nor lets all of the
/// right light through.
#[test]
fn real_film_loses_light() {
    let gpu = gpu();
    let (scene, view) = bench(Vec::new(), Colours::Even);
    let one = seen(&gpu, &scene, &view);
    let film = Polariser::FILM;
    let faces = 0.96_f64 * 0.96;
    let [along, across] = [film.along, film.across].map(f64::from);
    for (angle, right) in [
        (0.0, 0.5 * (along * along + across * across)),
        (FRAC_PI_2, along * across),
    ] {
        let film = Optic::Polariser(film);
        let (scene, view) = bench(
            vec![turned_sheet(0.0, 0.0, film), turned_sheet(0.5, angle, film)],
            Colours::Even,
        );
        let found = seen(&gpu, &scene, &view) / one;
        // What the sheets throw back and forth is left out of this.
        let right = right * faces * faces;
        println!("turned by {angle:.2}: {found:.6}, should be {right:.6}");
        assert!((found / right - 1.0).abs() < 0.01);
    }
}

/// A lamp seen in a pane of glass at Brewster's angle is polarised completely.
#[test]
fn glass_polarises_light_at_brewsters_angle() {
    let gpu = gpu();
    let index = Glass::Ideal.index(550.0);
    let angle = brewster(1.0, index) as f32;
    let from = vec3(libm::sinf(angle), libm::cosf(angle), 0.0);
    // So dark that nothing comes back from its lower side.
    let glass = Matter::Glass {
        glass: Glass::Ideal,
        tint: [0.0; 3],
        depth: 0.05,
        haze: Haze::NONE,
    };
    let scene = Scene {
        things: vec![
            Thing::new(Shape::block(vec3(1.0, 0.2, 1.0)), glass, Vec3::NEG_Y * 0.2),
            sheet(
                1.0,
                2.0 * vec3(-from.x, from.y, 0.0),
                vec3(from.x, -from.y, 0.0),
                lamp(Colours::Even, 1.0),
            ),
        ],
        ..Default::default()
    };
    let alone = Scene {
        sky: Sky::Even(1.0),
        ..Default::default()
    };
    let view = View {
        size: [128, 128],
        passes: 64,
        ..View::narrow(Eye::looking(2.0 * from, Vec3::ZERO, 0.1))
    };
    let one = seen(&gpu, &alone, &view);
    // The picture's right edge is across the plane of the light.
    let across = seen(&gpu, &scene, &view.through(0.0)) / one;
    let within = seen(&gpu, &scene, &view.through(FRAC_PI_2)) / one;
    let surface = Surface::new(1.0, index.into(), libm::cos(f64::from(angle)));
    let right = 0.5 * surface.rs.square();
    println!("across {across:.6}, should be {right:.6}; within {within:.2e}, should be 0");
    assert!((across - right).abs() < 6e-4);
    assert!(within < 2e-6);
}

/// Fresnel's rhomb: two total reflections turn light with a field at 45 degrees into light whose field
/// goes around.
#[test]
fn a_rhomb_of_glass_makes_circular_light() {
    let gpu = gpu();
    let index = Glass::Crown.index(550.0);
    // The larger of the two angles at which both parts of the field part by 45 degrees.
    let parting = |angle: f64| {
        let surface = Surface::new(index, Complex::ONE, libm::cos(angle));
        (surface.rs.conj() * surface.rp).angle().abs()
    };
    let (mut low, mut high) = (51.5_f64.to_radians(), 70.0_f64.to_radians());
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        if parting(middle) > std::f64::consts::FRAC_PI_4 {
            low = middle;
        } else {
            high = middle;
        }
    }
    println!("angle in the glass: {:.3} degrees", low.to_degrees());
    let angle = low as f32;
    // Light goes in along -z through the middle of a face across z, meets two parallel sides that are
    // inclined to it, and leaves through the middle of the other face.
    let half = 0.2;
    let (sine, cosine) = (libm::sinf(angle), libm::cosf(angle));
    let normal = vec3(0.0, sine, -cosine);
    let long = 2.0 * half * sine * sine / cosine;
    let rhomb = Shape::Cut(vec![
        Vec4::new(1.0, 0.0, 0.0, half),
        Vec4::new(-1.0, 0.0, 0.0, half),
        normal.extend(half),
        (-normal).extend(half),
        Vec4::new(0.0, 0.0, 1.0, long),
        Vec4::new(0.0, 0.0, -1.0, long),
    ]);
    let things = |glass: bool| {
        let mut things = vec![
            sheet(
                3.0,
                Vec3::NEG_Z * 3.0,
                Vec3::Z,
                lamp(Colours::Line(550.0), 1.0),
            ),
            Thing::new(
                Shape::Sheet([3.0, 3.0]),
                Matter::Optic(PERFECT),
                Vec3::NEG_Z * 2.0,
            )
            .turned(glam::Quat::from_rotation_z(FRAC_PI_4)),
        ];
        if glass {
            things.push(Thing::new(rhomb.clone(), clear(Glass::Crown), Vec3::ZERO));
        }
        Scene {
            things,
            ..Default::default()
        }
    };
    // Into the middle of the end that is in front.
    let middle = vec3(0.0, long * cosine / sine, 0.0);
    // Without the light that goes back and forth between the ends, which meets the sides more often.
    let settings = TraceSettings {
        bounces: 6,
        ..plain()
    };
    let eye = Eye::looking(middle + Vec3::Z * 3.0, middle, 0.1);
    let view = View {
        settings,
        passes: 512,
        ..View::narrow(eye)
    };
    let kinds = [FilterKind::RightHand, FilterKind::LeftHand];
    let one = seen(&gpu, &things(false), &view);
    let round = kinds.map(|kind| seen(&gpu, &things(true), &view.round(kind)) / one);
    let before = kinds.map(|kind| seen(&gpu, &things(false), &view.round(kind)) / one);
    // Both ends reflect a part.
    let index = Glass::Crown.index(550.0);
    let right = square(1.0 - square((index - 1.0) / (index + 1.0)));
    println!("circular parts before {before:.5?}, after {round:.5?}, should be {right:.5}");
    let most = round[0].max(round[1]);
    let least = round[0].min(round[1]);
    // The line is 12 nm wide, for which the angle isn't quite right.
    assert!(least / most < 1e-4 && (most - right).abs() < 0.005);
    assert!((before[0] - 0.5).abs() < 1e-3 && (before[1] - 0.5).abs() < 1e-3);
}

/// Plates between crossed sheets let `sin²(delay / 2)` of the light through.
#[test]
fn plates_delay_one_wave_as_they_should() {
    let gpu = gpu();
    let (scene, view) = bench(Vec::new(), Colours::Even);
    let one = seen(&gpu, &scene, &view);
    for (crystal, part, tilt) in [
        (Crystal::Quartz, 0.25, 0.0),
        (Crystal::Quartz, 0.5, 0.0),
        (Crystal::Calcite, 1.0, 0.0),
        (Crystal::MagnesiumFluoride, 2.0, 0.5),
        (Crystal::Quartz, 1.5, 0.9),
    ] {
        let plate = Plate::wave(crystal, part, 550.0);
        let mut middle = turned_sheet(0.3, FRAC_PI_4, Optic::Plate(plate));
        // Around the crystal's axis, so that the plane of the light is across it.
        middle.turn *= glam::Quat::from_rotation_x(tilt);
        let sheets = vec![
            turned_sheet(0.0, 0.0, PERFECT),
            middle,
            turned_sheet(0.8, FRAC_PI_2, PERFECT),
        ];
        let (scene, view) = bench(sheets, Colours::Even);
        let view = View {
            passes: 128,
            ..view
        };
        let found = seen(&gpu, &scene, &view) / one;
        let cosine = libm::cos(f64::from(tilt));
        let right = over_white(|length| {
            let [ordinary, other] = crystal.index(length);
            let delay = crystal::delay(
                [ordinary, other],
                f64::from(plate.thickness),
                length * 1e-9,
                cosine,
                [0.0, 0.0],
            );
            // Both faces, with all that goes back and forth.
            let index = 0.25 * (crystal.index(550.0)[0] + crystal.index(550.0)[1]) * 2.0;
            let surface = Surface::new(1.0, index.into(), cosine);
            let pass = |r: f64| libm::sqrt((1.0 - r) / (1.0 + r));
            let (s, p) = (pass(surface.rs.square()), pass(surface.rp.square()));
            // The axis lies across the plane of the light, so the crossed parts are s and p.
            let (a, b) = (0.5 * s, 0.5 * p);
            0.5 * (a * a + b * b - 2.0 * a * b * libm::cos(delay))
        });
        println!("{crystal:?} {part} waves, tilted by {tilt}: {found:.5}, should be {right:.5}");
        assert!((found - right).abs() < 1e-3);
    }
}

/// Without anything that polarises light, it makes no difference whether paths know about it.
#[test]
fn light_that_is_not_polarised_looks_the_same() {
    let gpu = gpu();
    let mirror = |roughness| Matter::Mirror {
        colour: [0.9, 0.8, 0.6],
        roughness,
    };
    let scene = Scene {
        things: vec![
            sheet(2.0, Vec3::ZERO, Vec3::Y, matte([0.7, 0.5, 0.4])),
            sheet(2.0, vec3(0.0, 1.0, -1.0), Vec3::Z, matte([0.4, 0.6, 0.8])),
            Thing::new(Shape::Ball(0.3), mirror(0.0), vec3(-0.5, 0.3, 0.0)),
            Thing::new(
                Shape::Ball(0.3),
                Matter::Cloud(Haze {
                    scatter: 2.0,
                    toward: Toward::Ahead(0.5),
                }),
                vec3(0.4, 0.4, 0.2),
            ),
            Thing::new(
                Shape::Ball(0.15),
                lamp(Colours::Even, 8.0),
                vec3(0.3, 1.4, 0.3),
            ),
        ],
        ..Default::default()
    };
    for (name, settings) in [("plain", plain()), ("all", joined(true, true, true))] {
        let view = View {
            eye: Eye::looking(vec3(0.0, 0.8, 2.6), vec3(0.0, 0.5, 0.0), 0.7),
            size: [64, 48],
            settings,
            passes: 8,
            part: 16,
            filter: None,
            opening: None,
            polarised: false,
        };
        let without = trace(&gpu, &scene, &view);
        let with = trace(
            &gpu,
            &scene,
            &View {
                polarised: true,
                ..view
            },
        );
        let worst = (without.iter().zip(&with))
            .map(|(a, b)| f64::from((a[1] - b[1]).abs()))
            .fold(0.0, f64::max);
        let bright = mean(&without);
        println!(
            "{name}: {bright:.5} without, {:.5} with, largest difference {worst:.2e}",
            mean(&with)
        );
        assert!((mean(&with) / bright - 1.0).abs() < 1e-4);
    }
}

/// Things that absorb nothing under an even sky can't be seen, also if paths know their polarisation.
#[test]
fn nothing_is_lost_or_made_with_polarised_light() {
    let gpu = gpu();
    let glass = clear(Glass::Flint);
    let white = |roughness| Matter::Mirror {
        colour: [1.0; 3],
        roughness,
    };
    let block = Shape::block(vec3(0.6, 0.5, 0.4));
    let cases = [
        ("matte ball", Shape::Ball(0.8), matte([1.0; 3]), 0.01),
        ("mirror", block.clone(), white(0.0), 1e-3),
        ("rough", Shape::Ball(0.8), white(0.6), 0.01),
        ("glass ball", Shape::Ball(0.8), glass, 0.01),
        ("glass block", block, glass, 0.01),
        ("prism", Shape::bar(3, 0.8, 0.7), glass, 0.01),
        ("gem", Shape::brilliant(0.8), clear(Glass::Diamond), 0.015),
        (
            "half a wave of quartz",
            Shape::Sheet([0.7, 0.7]),
            Matter::Optic(Optic::Plate(Plate::wave(Crystal::Quartz, 0.5, 550.0))),
            0.01,
        ),
    ];
    let sky = Scene {
        sky: Sky::Even(1.0),
        ..Default::default()
    };
    let view = View {
        eye: Eye::looking(vec3(0.3, 0.9, 3.0), Vec3::ZERO, 0.6),
        size: [48, 48],
        settings: TraceSettings {
            bounces: 200,
            ..plain()
        },
        passes: 24,
        part: 16,
        filter: None,
        opening: None,
        polarised: true,
    };
    for view in [view, view.through(0.4)] {
        let one = seen(&gpu, &sky, &view);
        for (name, shape, matter, most) in cases.clone() {
            let scene = Scene {
                things: vec![Thing::new(shape, matter, Vec3::ZERO)],
                ..sky.clone()
            };
            let found = seen(&gpu, &scene, &view) / one;
            println!(
                "{name}, filter {}: {found:.5} of the light",
                view.filter.is_some()
            );
            assert!((found - 1.0).abs() < most, "{name}: {found}");
        }
    }
}

/// A room with lamps behind sheets, glass, metal, a mirror, and haze.
fn polarised_room() -> (Scene, Eye) {
    let mut preset = PresetId::Room.build();
    let scene = &mut preset.scene;
    for thing in &mut scene.things {
        if let Matter::Lamp(lamp) = &mut thing.matter {
            thing.shape = Shape::Sheet([0.7, 0.7]);
            lamp.radiance = 6.0;
        }
    }
    scene.things.extend([
        Thing::new(
            Shape::Ball(0.25),
            Matter::Metal {
                metal: Metal::Gold,
                roughness: 0.3,
            },
            vec3(0.3, 0.25, 1.0),
        ),
        Thing::new(
            Shape::block(vec3(0.3, 0.2, 0.25)),
            clear(Glass::Water),
            vec3(-0.7, 0.2, 0.8),
        ),
        Thing::new(
            Shape::Sheet([0.5, 0.4]),
            Matter::Optic(Optic::Polariser(Polariser::FILM)),
            vec3(0.1, 0.7, 1.5),
        )
        .turned(glam::Quat::from_rotation_y(0.4)),
        Thing::new(
            Shape::Sheet([0.9, 0.9]),
            Matter::Optic(Optic::Polariser(Polariser::PERFECT)),
            vec3(0.0, 2.0, 0.0),
        )
        .turned(ferron_photons::volume::presets::facing(Vec3::Y)),
        Thing::new(
            Shape::Sheet([0.25, 0.25]),
            Matter::Optic(Optic::Plate(Plate::wave(Crystal::Quartz, 0.7, 550.0))),
            vec3(0.5, 0.9, 0.6),
        ),
    ]);
    (preset.scene.clone(), preset.eye())
}

/// All ways to join paths must give the light that the plain way gives. A few runs with other random
/// numbers tell how far chance can move each part of the picture.
#[test]
fn every_way_to_join_polarised_paths_gives_the_same_light() {
    let gpu = gpu();
    let (scene, eye) = polarised_room();
    let view = View {
        eye,
        size: [64, 64],
        settings: plain(),
        passes: 48,
        part: 16,
        filter: None,
        opening: None,
        polarised: true,
    }
    .through(0.5);
    compare_ways(&gpu, &scene, &view);
}

/// The sky at right angles to the Sun is polarised.
#[test]
fn the_sky_is_polarised_across_the_sun() {
    let gpu = gpu();
    let scene = Scene {
        sun: Some(Sun {
            toward: Vec3::X,
            colours: Colours::Even,
            strength: 1.0,
            radius: 0.27,
        }),
        sky: Sky::Clear {
            low: [1.0; 3],
            high: [1.0; 3],
            most: 0.75,
        },
        ..Default::default()
    };
    for (toward, part) in [
        (Vec3::Y, 0.75),
        (vec3(1.0, 1.0, 0.0), 0.75 / 3.0),
        (vec3(0.0, 1.0, 1.0), 0.75),
    ] {
        // The field stands across the Sun and the place in the sky.
        let toward = toward.normalize();
        let field = toward.cross(Vec3::X).normalize();
        let eye = Eye {
            up: field,
            ..Eye::looking(Vec3::ZERO, toward, 0.01)
        };
        let view = View::narrow(eye);
        let [along, across] =
            [FRAC_PI_2, 0.0].map(|angle| seen(&gpu, &scene, &view.through(angle)));
        let found = (along - across) / (along + across);
        println!("{toward}: {found:.4} polarised, should be {part:.4}");
        assert!((found - part).abs() < 1e-3);
    }
}
