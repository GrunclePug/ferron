//! What a denoiser gets for things that need light to be a wave.

use ferron_gpu::{GpuContext, read_float_texture};
use ferron_photons::volume::optics::{Base, Film, Grating, Index, Optic, Polariser};
use ferron_photons::volume::presets::{PresetId, matte};
use ferron_photons::volume::scene::{Eye, Matter, Scene, Thing};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::spectrum::{Glass, Metal, develop};
use ferron_photons::volume::tracer::{Look, Tracer};
use ferron_photons::volume::{Guides, LiveFilm, Pacer};
use glam::{DVec3, Vec3, vec3};

use super::common::*;

/// Diffuse and specular colour, normal with roughness, and depth in the middle of what an eye sees.
fn middle(gpu: &GpuContext, scene: &Scene, eye: Eye) -> [[f32; 4]; 4] {
    const SIDE: u32 = 9;
    let mut tracer = Tracer::new(gpu, SIDE, SIDE, 64).expect("fits the limits");
    let mut guides = Guides::new(gpu, SIDE, SIDE).expect("lavapipe has enough textures");
    tracer.set_scene(scene).expect("a scene that can be drawn");
    tracer.set_eye(eye);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    guides
        .encode(gpu, &mut encoder, &mut tracer)
        .expect("fits the limits");
    gpu.queue.submit(Some(encoder.finish()));
    [
        guides.diffuse(),
        guides.specular(),
        guides.normal(),
        guides.motion(),
    ]
    .map(|texture| read_float_texture(gpu, texture).expect("reads it")[(SIDE * SIDE / 2) as usize])
}

/// Linear Rec. 709 of a part of white light.
fn rgb_of(value: impl Fn(f64) -> f64) -> DVec3 {
    let white = DVec3::from_array(xyz_of(|_| 1.0));
    (develop(white) * DVec3::from_array(xyz_of(value))).clamp(DVec3::ZERO, DVec3::ONE)
}

/// The guides have the colours that films have in white light, and say whether one sees the film or what is
/// behind it.
#[test]
fn a_denoiser_gets_the_colours_of_films() {
    let gpu = gpu();
    let soap = |thick| Film::one(Index::Glass(Glass::Water), thick);
    let oil = |thick| Film::one(Index::Even(2.0, 0.0), thick);
    let mut worst = 0.0_f64;
    for degrees in [0.0_f32, 50.0] {
        let (sin, cos) = libm::sincosf(degrees.to_radians());
        let toward = vec3(0.0, sin, cos);
        let eye = Eye::looking(3.0 * toward, Vec3::ZERO, 0.01);
        for thick in [60.0_f32, 250.0, 420.0, 800.0] {
            for (name, optic, behind) in [
                ("soap in air", Optic::Skin(soap(thick)), None),
                (
                    "a layer on silver",
                    Optic::Coated(
                        Base::Metal {
                            metal: Metal::Silver,
                            roughness: 0.2,
                        },
                        oil(thick),
                    ),
                    Some(Metal::Silver.index()),
                ),
            ] {
                let scene = Scene {
                    things: vec![
                        Thing::new(Shape::Sheet([1.0, 1.0]), Matter::Optic(optic), Vec3::ZERO),
                        sheet(3.0, -2.0 * toward, toward, matte([0.0; 3])),
                    ],
                    ..Default::default()
                };
                let [diffuse, specular, normal, motion] = middle(&gpu, &scene, eye);
                let film = match optic {
                    Optic::Skin(film) | Optic::Coated(_, film) => film,
                    _ => unreachable!("both are films"),
                };
                let right = rgb_of(|length| {
                    let base = behind.map_or(1.0.into(), |[n, k]| {
                        ferron_photons::volume::optics::complex::complex(n.at(length), k.at(length))
                    });
                    film.at(length, 1.0, base, cos.into(), 1.0)
                        .reflection()
                        .whole
                });
                let found = DVec3::from_array([0, 1, 2].map(|i| f64::from(specular[i])));
                let off = (found - right).abs().max_element();
                worst = worst.max(off);
                println!("{name}, {thick} nm, {degrees} degrees: {found:.3}, should be {right:.3}");
                assert_eq!(diffuse[..3], [0.0; 3]);
                assert!((normal[2] - 1.0).abs() < 1e-3, "{normal:?}");
                assert!((motion[2] - 3.0).abs() < 1e-2, "{motion:?}");
            }
        }
    }
    println!("off by at most {worst:.3}");
    assert!(worst < 0.06, "{worst}");
    // In front of something bright, that is what one sees.
    let eye = Eye::looking(3.0 * Vec3::Z, Vec3::ZERO, 0.01);
    let before = |optic| Scene {
        things: vec![
            Thing::new(Shape::Sheet([1.0, 1.0]), Matter::Optic(optic), Vec3::ZERO),
            sheet(3.0, Vec3::NEG_Z, Vec3::Z, matte([0.6, 0.5, 0.4])),
        ],
        ..Default::default()
    };
    let [diffuse, specular, normal, motion] = middle(&gpu, &before(Optic::Skin(soap(100.0))), eye);
    println!("a wall behind soap: {diffuse:.3?} and {specular:.3?}, {normal:?}, {motion:?}");
    assert!((diffuse[0] / (1.0 - specular[0]) - 0.6).abs() < 1e-3);
    assert_eq!((normal[3], motion[2]), (1.0, 4.0));
    let [diffuse, ..] = middle(&gpu, &before(Optic::Polariser(Polariser::PERFECT)), eye);
    println!("behind a sheet that takes half: {diffuse:.3?}");
    assert!((diffuse[0] - 0.3).abs() < 1e-3);
    let [_, specular, normal, _] = middle(&gpu, &before(Optic::Grating(Grating::CD)), eye);
    println!("grooves: {specular:?}, {normal:?}");
    assert!(specular[0] > 0.8 && normal[3] > 0.1);
}

/// Frames of one pass each differ, and their mean is the picture that a long run gets, for films too.
#[test]
fn live_pictures_of_films_have_the_right_light() {
    let gpu = gpu();
    const SIDE: u32 = 24;
    for id in [PresetId::Bubble, PresetId::Stress] {
        let preset = id.build();
        let mut long = Tracer::new(&gpu, SIDE, SIDE, 1024).expect("fits the limits");
        preset.show(&mut long).expect("can be drawn");
        for _ in 0..384 {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            long.encode(&gpu, &mut encoder);
            gpu.queue.submit(Some(encoder.finish()));
        }
        let mean = |film: &[[f32; 3]]| {
            let sum: DVec3 = (film.iter())
                .map(|xyz| Vec3::from_array(*xyz).as_dvec3())
                .sum();
            sum / film.len() as f64
        };
        let look = Look {
            exposure: 1.0,
            white: preset.white,
            chosen: None,
        };
        let white = look.white().xyz();
        let right = mean(&long.read(&gpu).expect("reads the film")) / white;
        let mut live = LiveFilm::new(&gpu, [SIDE; 2], 1024).expect("fits the limits");
        preset.show(live.tracer()).expect("can be drawn");
        let mut pacer = Pacer::new(&gpu, 1000.0);
        let mut sum = DVec3::ZERO;
        const FRAMES: u32 = 256;
        for _ in 0..FRAMES {
            live.picture(&gpu, &mut pacer, &look)
                .expect("fits the limits");
            let light = read_float_texture(&gpu, live.light()).expect("reads it");
            let light: Vec<[f32; 3]> = light.iter().map(|[x, y, z, _]| [*x, *y, *z]).collect();
            sum += mean(&light) / f64::from(FRAMES);
        }
        let off = (sum / right - 1.0).abs().max_element();
        println!(
            "{}: {sum:.5}, should be {right:.5}, off by {off:.4}",
            id.slug()
        );
        assert!(off < 0.03, "{off}");
    }
}
