//! Diffraction at the opening of the camera.

use ferron_gpu::read_float_texture;
use ferron_photons::volume::optics::Opening;
use ferron_photons::volume::presets::{clear, matte};
use ferron_photons::volume::scene::{Colours, Eye, Scene, Sky, Thing};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::spectrum::Glass;
use ferron_photons::volume::tracer::{Look, Tracer};
use ferron_photons::volume::{LiveFilm, Pacer};
use glam::{DVec2, Vec3, dvec2, vec3};

use super::common::*;

const SIDE: u32 = 64;
/// Edge of a pixel in radians.
const PIXEL: f64 = 1e-3;
/// Angle from the middle of the lamp to its edge.
const LAMP: f64 = 2.2e-3;
const RADIANCE: f32 = 1000.0;

/// A small round lamp in the dark, a little beside the middle of the picture.
fn small_lamp() -> (Scene, View, DVec2) {
    let place = vec3(0.03, 0.05, -10.0);
    let radius = 10.0 * LAMP as f32;
    let scene = Scene {
        things: vec![Thing::new(
            Shape::Disc(radius, 0.0),
            lamp(Colours::Even, RADIANCE),
            place,
        )],
        ..Default::default()
    };
    let eye = Eye {
        height: SIDE as f32 * PIXEL as f32,
        ..Eye::looking(Vec3::ZERO, Vec3::NEG_Z, 1.0)
    };
    let middle = place.normalize().as_dvec3();
    (scene, View::wide(eye, SIDE, 256), dvec2(middle.x, middle.y))
}

/// The star around a lamp is as bright in each pixel as the formula says, for each kind of opening.
#[test]
fn a_small_lamp_becomes_a_star() {
    let gpu = gpu();
    let (scene, view, lamp) = small_lamp();
    // Places in the picture, in pixels from its upper left corner, as directions.
    let seen = |at: DVec2| {
        let at = at - 0.5 * f64::from(SIDE);
        PIXEL * dvec2(at.x, -at.y)
    };
    let corner = |index: usize| {
        let side = SIDE as usize;
        dvec2((index % side) as f64, (index / side) as f64)
    };
    // Places in the pixel that looks and in the one that shines, spread evenly over both (Roberts 2018).
    let pair = |at: u32| {
        let step = |by: f64| libm::fmod(0.5 + f64::from(at) * by, 1.0);
        let here = dvec2(step(0.856_674_883_9), step(0.733_891_856_6));
        (here, dvec2(step(0.628_706_721_0), step(0.538_597_257_2)))
    };
    // Where light comes from, and how much. It counts from anywhere in its pixel.
    let places: Vec<(DVec2, f64)> = (0..(SIDE * SIDE) as usize)
        .map(|index| {
            let parts =
                (0..400).map(|at| dvec2(f64::from(at % 20) + 0.5, f64::from(at / 20) + 0.5));
            let covered =
                parts.filter(|part| (seen(corner(index) + *part / 20.0) - lamp).length() < LAMP);
            let light = covered.count() as f64 / 400.0 * f64::from(RADIANCE);
            (corner(index), light)
        })
        .filter(|(_, light)| *light > 0.0)
        .collect();
    // Fringes as wide as two pixels, and four times as many within each pixel.
    for (blades, width) in [
        (0, 0.6e-3),
        (5, 0.6e-3),
        (6, 0.6e-3),
        (0, 2.4e-3),
        (6, 2.4e-3),
    ] {
        let opening = Opening {
            width,
            blades,
            turn: 0.4,
        };
        let film = trace(
            &gpu,
            &scene,
            &View {
                opening: Some(opening),
                passes: 4096,
                ..view
            },
        );
        // Farther out than this many pixels, and what is there. Right beside the lamp, chance moves single
        // pixels by much more.
        let mut rings = [4.5, 8.0, 14.0, 22.0].map(|from| (from, [0.0; 3]));
        for index in (0..film.len()).step_by(11) {
            let far = (seen(corner(index) + 0.5) - lamp).length() / PIXEL;
            let Some((_, sums)) = rings.iter_mut().rfind(|(from, _)| far > *from) else {
                continue;
            };
            let mut count = 0;
            let [_, right, _] = xyz_of_steps(32, |length| {
                let mut sum = 0.0;
                for (at, light) in &places {
                    for _ in 0..80 {
                        let (here, there) = pair(count);
                        count += 1;
                        let apart = seen(*at + there) - seen(corner(index) + here);
                        sum += light * opening.strength(length, apart);
                    }
                }
                sum * PIXEL * PIXEL / 80.0
            });
            let found = f64::from(film[index][1]);
            sums[0] += right;
            sums[1] += found;
            sums[2] += (found - right).abs();
        }
        for (from, [right, found, off]) in rings {
            println!(
                "{blades} blades, {:.1} mm, more than {from} pixels away: {:.4} of the light that \
                 should be there, pixels are off by {:.3} of it",
                1e3 * width,
                found / right,
                off / right
            );
            assert!((found / right - 1.0).abs() < 0.025);
            assert!(off / right < 0.035);
        }
    }
}

/// Light that goes somewhere else is missing where it was, and an even picture doesn't change at all.
#[test]
fn an_opening_neither_makes_nor_takes_light() {
    let gpu = gpu();
    let (scene, view, _) = small_lamp();
    let with = |blades| View {
        opening: Some(Opening {
            width: 0.6e-3,
            blades,
            turn: 0.4,
        }),
        ..view
    };
    let view = View {
        passes: 4096,
        ..view
    };
    let with = |blades| View {
        passes: 4096,
        ..with(blades)
    };
    let before = seen(&gpu, &scene, &view);
    for blades in [0, 6] {
        let after = seen(&gpu, &scene, &with(blades));
        println!("{blades} blades: {:.5} of the light", after / before);
        assert!((after / before - 1.0).abs() < 4e-3);
    }
    let even = Scene {
        sky: Sky::Even(0.4),
        ..Default::default()
    };
    assert!(
        trace(&gpu, &even, &view) == trace(&gpu, &even, &with(6)),
        "an even sky changes"
    );
}

/// A lamp above a ball of glass on a floor, through a very small opening.
#[test]
fn every_way_to_join_paths_finds_the_light_behind_an_opening() {
    let gpu = gpu();
    let scene = Scene {
        things: vec![
            Thing::new(Shape::Sheet([2.0, 2.0]), matte([0.6; 3]), Vec3::ZERO)
                .turned(ferron_photons::volume::presets::facing(Vec3::Y)),
            Thing::new(Shape::Ball(0.4), clear(Glass::Crown), vec3(0.0, 0.6, 0.0)),
            sheet(
                0.25,
                vec3(0.2, 2.4, 0.3),
                Vec3::NEG_Y,
                lamp(Colours::Glow(4000.0), 8.0),
            ),
        ],
        ..Default::default()
    };
    let view = View {
        opening: Some(Opening {
            width: 1.5e-5,
            blades: 5,
            turn: 0.0,
        }),
        part: 8,
        ..View::wide(
            Eye::looking(vec3(0.0, 1.6, 3.0), vec3(0.0, 0.7, 0.0), 0.9),
            32,
            192,
        )
    };
    compare_ways(&gpu, &scene, &view);
}

/// Live pictures have the same star, and taking the opening away brings the old picture back.
#[test]
fn live_pictures_have_stars_too() {
    let gpu = gpu();
    let (scene, view, _) = small_lamp();
    let opening = Opening {
        width: 0.6e-3,
        blades: 6,
        turn: 0.4,
    };
    let right = trace(
        &gpu,
        &scene,
        &View {
            opening: Some(opening),
            ..view
        },
    );
    let look = Look::default();
    let white = look.white().xyz().y;
    let mut live = LiveFilm::new(&gpu, view.size, 64).expect("fits the limits");
    live.tracer().set_scene(&scene).expect("can be drawn");
    live.tracer().set_eye(view.eye);
    live.tracer().set_opening(Some(opening));
    let mut pacer = Pacer::new(&gpu, 1000.0);
    let mut sums = vec![0.0; right.len()];
    const FRAMES: u32 = 256;
    for _ in 0..FRAMES {
        live.picture(&gpu, &mut pacer, &look)
            .expect("fits the limits");
        let light = read_float_texture(&gpu, live.light()).expect("reads it");
        for (sum, light) in sums.iter_mut().zip(&light) {
            assert!(light[1] >= 0.0, "a denoiser can't take this: {light:?}");
            *sum += f64::from(light[1]) * white / f64::from(FRAMES);
        }
    }
    let far = |index: usize| {
        let at = |at: usize| (at as f64 + 0.5 - f64::from(SIDE) / 2.0).abs();
        at(index % SIDE as usize).max(at(index / SIDE as usize)) > 10.0
    };
    let sum = |value: &dyn Fn(usize) -> f64| {
        (0..right.len())
            .filter(|at| far(*at))
            .map(value)
            .sum::<f64>()
    };
    let (found, wanted) = (sum(&|at| sums[at]), sum(&|at| right[at][1].into()));
    println!("star: {:.4} of its light in live pictures", found / wanted);
    assert!((found / wanted - 1.0).abs() < 0.03);

    let mut tracer = Tracer::new(&gpu, SIDE, SIDE, 64).expect("fits the limits");
    tracer.set_scene(&scene).expect("can be drawn");
    tracer.set_eye(view.eye);
    let mut picture = |opening| {
        tracer.set_opening(opening);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        for _ in 0..4 {
            tracer.encode(&gpu, &mut encoder);
        }
        gpu.queue.submit(Some(encoder.finish()));
        tracer.read(&gpu).expect("reads the film")
    };
    let before = picture(None);
    assert!(picture(Some(opening)) != before);
    assert!(picture(None) == before, "the old picture doesn't come back");
}
