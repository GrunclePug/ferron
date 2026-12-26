//! Pictures for eyes on the graphics card: the glowing disk and the paths to the sky against the
//! slow way in `f64`, and the light of stars against the formula for a lens.

use std::f64::consts::PI;

use ferron_blackhole::gas::{GlowingDisk, SoftDisk};
use ferron_blackhole::gas_tracer::Eye;
use ferron_blackhole::observer::{Motion, Observer};
use ferron_blackhole::rays::{Kerr, Place};
use ferron_blackhole::reference::Afar;
use ferron_blackhole::sky::{SkyLook, Star, Stars};
use ferron_blackhole::visible_tracer::{Colours, VisibleTracer, VisibleView, Writes};
use ferron_gpu::{GpuContext, read_buffer, read_float_texture};
use glam::{DMat3, DVec3};

const PIXELS: u32 = 64;

fn card() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

fn draw(gpu: &GpuContext, tracer: &mut VisibleTracer, view: &VisibleView) {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    tracer.encode(gpu, &mut encoder, view, Writes::default());
    gpu.queue.submit(Some(encoder.finish()));
}

const DISK: SoftDisk = SoftDisk {
    height: 0.05,
    outer: 20.0,
    depth: 6.0,
    kelvin: 6500.0,
    roughness: 0.0,
};

/// One colour of a smooth disk, from the side and from above.
#[test]
fn a_disk_agrees() {
    let gpu = card();
    let frequency = 5.5e14;
    let mut tracer = VisibleTracer::new(
        &gpu,
        [PIXELS; 2],
        Stars::new(&gpu, &[]),
        Colours::One(frequency),
    )
    .unwrap();
    for (spin, theta) in [(0.0, 1.45), (0.9, 1.3), (0.9, 0.4)] {
        let kerr = Kerr { spin };
        let camera = Afar {
            theta,
            phi: 0.0,
            width: 30.0,
            time: 0.0,
            pixels: PIXELS as usize,
        };
        let gas = GlowingDisk {
            disk: DISK,
            frequency,
        };
        let slow = camera.picture(kerr, &gas, 3.0);
        let all: f64 = slow.iter().map(|light| light[0]).sum();
        let most = slow.iter().map(|light| light[0]).fold(0.0, f64::max);
        let errors = [1.0, 2.0].map(|fineness| {
            let view = VisibleView {
                kerr,
                eye: Eye::Afar {
                    theta,
                    phi: 0.0,
                    width: 30.0,
                    time: 0.0,
                    roll: 0.0,
                },
                disk: Some(DISK),
                white: 6500.0,
                sky: None,
                fineness,
            };
            draw(&gpu, &mut tracer, &view);
            let fast: Vec<[f32; 4]> =
                read_buffer(&gpu, tracer.glow(), (PIXELS * PIXELS) as usize).unwrap();
            let mut mean = 0.0;
            let mut worst: f64 = 0.0;
            for (fast, slow) in fast.iter().zip(&slow) {
                let apart = (f64::from(fast[1]) - slow[0]).abs();
                mean += apart / all;
                worst = worst.max(apart / most);
            }
            println!(
                "spin {spin}, angle {theta}, steps {fineness}: {mean:.1e} on average, \
                 {worst:.1e} at worst"
            );
            assert!(worst < 0.01);
            mean
        });
        assert!(errors[0] < 8e-3 && errors[1] < 2e-3);
    }
}

/// Where rays end on the sky, and how much redder light is there, for eyes that rest, circle, and
/// fall, outside and inside of the horizon.
#[test]
fn the_sky_agrees() {
    let gpu = card();
    let mut tracer =
        VisibleTracer::new(&gpu, [PIXELS; 2], Stars::new(&gpu, &[]), Colours::Eye).unwrap();
    // The last numbers are how far the eye looks away from the hole, and the most that 99 in 100
    // rays may be off.
    for (spin, radius, theta, motion, right, most) in [
        (0.0, 30.0, PI / 2.0, Motion::AtRest, 0.3, 3e-5),
        (0.9, 1000.0, 1.2, Motion::AtRest, 0.3, 3e-5),
        (0.9, 8.0, PI / 2.0, Motion::Orbit, 0.3, 1e-4),
        (0.9, 2.0, 1.0, Motion::Dragged, 2.8, 1e-4),
        (0.9, 6.0, 1.3, Motion::Falling, 0.3, 1e-4),
        (0.9, 1.45, 1.3, Motion::Falling, 1.2, 1e-4),
        (0.9, 1.2, 1.3, Motion::Falling, 1.6, 1e-4),
        // Some light has a tenth of a thousandth of its energy left there, and `f32` few digits.
        (0.0, 0.3, 1.3, Motion::Falling, 1.6, 1e-2),
    ] {
        let kerr = Kerr { spin };
        let place = Place::new(0.0, radius, theta, 0.4);
        // A little off, so that no ray goes exactly along the axis.
        let observer = Observer::new(kerr, place, motion)
            .unwrap()
            .turned(right, 0.05);
        let field = 1.4;
        let view = VisibleView {
            kerr,
            eye: Eye::Near { observer, field },
            disk: None,
            white: 6500.0,
            sky: None,
            fineness: 1.0,
        };
        draw(&gpu, &mut tracer, &view);
        let ways: Vec<[f32; 4]> =
            read_buffer(&gpu, tracer.ways(), (PIXELS * PIXELS) as usize).unwrap();
        let pixel = 2.0 * libm::tan(0.5 * field) / f64::from(PIXELS);
        let (mut angles, mut shifts, mut other) = (Vec::new(), Vec::new(), 0);
        for (index, way) in ways.iter().enumerate() {
            let at = |index: u32| (f64::from(index) + 0.5 - 0.5 * f64::from(PIXELS)) * pixel;
            let index = index as u32;
            let to = DVec3::new(at(index % PIXELS), -at(index / PIXELS), 1.0);
            let mut ray = observer.sees(to);
            let end = loop {
                if ray.is_dark() {
                    break None;
                }
                let step = ray.stride(0.03);
                if let Some(last) = ray.to_the_end(step) {
                    ray.step(last);
                    break Some(ray.sky());
                }
                ray.step(step);
            };
            let fast = DVec3::new(way[0].into(), way[1].into(), way[2].into());
            match (end, way[3] > 0.0) {
                (Some(end), true) => {
                    angles.push(fast.angle_between(end));
                    shifts.push((f64::from(way[3]) / ray.energy.abs() - 1.0).abs());
                }
                (None, false) => {}
                _ => other += 1,
            }
        }
        angles.sort_by(f64::total_cmp);
        shifts.sort_by(f64::total_cmp);
        let share = |list: &[f64], part: f64| list[((list.len() - 1) as f64 * part) as usize];
        println!(
            "{motion:?} at {radius}: {} rays, {:.1e} rad for half of them, {:.1e} for 99 in 100, \
             shift {:.1e}, {other} end elsewhere",
            angles.len(),
            share(&angles, 0.5),
            share(&angles, 0.99),
            share(&shifts, 1.0),
        );
        assert!(angles.len() > 1000 && other <= 10);
        assert!(share(&angles, 0.5) < 3e-6 && share(&angles, 0.99) < most);
        assert!(share(&shifts, 0.99) < 1e-4);
    }
}

/// Which pixels see the hole and which the sky, for eyes on the way in: the graphics card against
/// the formula. Only pixels on the edge itself can be wrong.
#[test]
fn the_shadow_is_where_it_should_be() {
    let gpu = card();
    let size = [160, 90];
    let stars = Stars::new(&gpu, &[]);
    let mut tracer = VisibleTracer::new(&gpu, size, stars, Colours::Eye).unwrap();
    for (spin, radius, turned) in [
        (0.9, 12.0, 0.0),
        (0.9, 1.45, 0.4),
        (0.9, 0.8, 0.0),
        (0.9, 0.8, 1.5),
        (0.998, 1.0, 0.5),
        (0.0, 1.0, 0.7),
        (0.0, 0.1, 1.2),
    ] {
        let kerr = Kerr { spin };
        let place = Place::new(0.0, radius, 1.35, 0.0);
        let observer = Observer::new(kerr, place, Motion::Falling)
            .unwrap()
            .turned(turned, 0.0);
        let field = 1.7;
        let view = VisibleView {
            kerr,
            eye: Eye::Near { observer, field },
            disk: None,
            white: 6500.0,
            sky: None,
            fineness: 1.0,
        };
        draw(&gpu, &mut tracer, &view);
        let count = (size[0] * size[1]) as usize;
        let ways: Vec<[f32; 4]> = read_buffer(&gpu, tracer.ways(), count).unwrap();
        let [width, height] = size.map(f64::from);
        let pixel = 2.0 * libm::tan(0.5 * field) / height;
        let sees_hole = |x: f64, y: f64| {
            let to = DVec3::new((x - 0.5 * width) * pixel, (0.5 * height - y) * pixel, 1.0);
            observer.sees(to).is_of_the_hole()
        };
        let (mut wrong, mut far, mut dark) = (0, 0, 0);
        for (index, way) in ways.iter().enumerate() {
            let x = (index as u32 % size[0]) as f64 + 0.5;
            let y = (index as u32 / size[0]) as f64 + 0.5;
            let hole = sees_hole(x, y);
            dark += u32::from(hole);
            if hole != (way[3] == 0.0) {
                wrong += 1;
                let around = [(0.05, 0.0), (-0.05, 0.0), (0.0, 0.05), (0.0, -0.05)];
                far += u32::from(around.iter().all(|(a, b)| sees_hole(x + a, y + b) == hole));
            }
        }
        println!(
            "spin {spin} at {radius}: {dark} see the hole, {wrong} are wrong, {far} off the edge"
        );
        assert!(wrong <= 3 && far == 0);
    }
}

/// A star behind a hole that is far away gets `(u² + 2) / (u √(u² + 4))` times as bright, where `u`
/// is how far it is from being exactly behind, against the size of its Einstein ring. Far from the
/// hole it keeps its light, wherever it is between the rays.
#[test]
fn stars_keep_their_light() {
    let gpu = card();
    let radius = 1e5;
    let kerr = Kerr { spin: 0.0 };
    let place = Place::new(0.0, radius, PI / 2.0, 0.0);
    let observer = Observer::new(kerr, place, Motion::AtRest).unwrap();
    let ring = libm::sqrt(4.0 / radius);
    let field = 8.0 * ring;
    let side = 384;
    let view = VisibleView {
        kerr,
        eye: Eye::Near { observer, field },
        disk: None,
        white: 6500.0,
        sky: Some(SkyLook {
            turn: DMat3::IDENTITY,
            stars: 1.0,
            milky_way: 0.0,
        }),
        fineness: 1.0,
    };
    // Sterads of a pixel in the middle.
    let pixel = 2.0 * libm::tan(0.5 * field) / f64::from(side);
    for (east, north) in [(0.5, 0.0), (0.6, 0.8), (0.3, -1.2), (-2.0, 0.1), (3.0, 2.0)] {
        let to = DVec3::new(-1.0, -east * ring, north * ring);
        let star = Star {
            direction: to.normalize(),
            light: 1e-6,
            kelvin: 6500.0,
        };
        let mut tracer =
            VisibleTracer::new(&gpu, [side; 2], Stars::new(&gpu, &[star]), Colours::Eye).unwrap();
        draw(&gpu, &mut tracer, &view);
        let picture = read_float_texture(&gpu, tracer.picture()).unwrap();
        let light: f64 = picture
            .iter()
            .map(|pixel| {
                0.2126 * f64::from(pixel[0])
                    + 0.7152 * f64::from(pixel[1])
                    + 0.0722 * f64::from(pixel[2])
            })
            .sum::<f64>()
            * pixel
            * pixel;
        let u = libm::hypot(east, north);
        let wanted = (u * u + 2.0) / (u * libm::sqrt(u * u + 4.0));
        let lit = picture.iter().filter(|pixel| pixel[1] > 0.0).count();
        println!(
            "{u:.2} rings away: {:.4} times as bright, {wanted:.4} by the formula, in {lit} pixels",
            light / star.light
        );
        assert!((light / star.light / wanted - 1.0).abs() < 0.03);
        // Points, and not arcs.
        assert!(lit < 100);
    }
}

/// The same picture twice is the same to the last bit, with clouds and stars too.
#[test]
fn pictures_repeat() {
    let gpu = card();
    let kerr = Kerr { spin: 0.9 };
    let place = Place::new(700.0, 40.0, 1.4, 0.0);
    let observer = Observer::new(kerr, place, Motion::AtRest).unwrap();
    let view = VisibleView {
        kerr,
        eye: Eye::Near {
            observer,
            field: 1.0,
        },
        disk: Some(SoftDisk {
            roughness: 0.6,
            ..DISK
        }),
        white: 6500.0,
        sky: Some(SkyLook {
            turn: DMat3::IDENTITY,
            stars: 1e-5,
            milky_way: 1e-4,
        }),
        fineness: 1.0,
    };
    let picture = || {
        let stars = Stars::new(&gpu, &Star::made_up(5000, 3));
        let mut tracer =
            VisibleTracer::new(&gpu, [PIXELS; 2], stars, Colours::Eye).expect("the size is fine");
        draw(&gpu, &mut tracer, &view);
        read_float_texture(&gpu, tracer.picture()).expect("the device works")
    };
    let first = picture();
    assert!(first.iter().flatten().all(|part| part.is_finite()));
    assert_eq!(first, picture());
}
