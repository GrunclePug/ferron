//! The grains of a laser's light.

use ferron_gpu::{GpuContext, read_float_texture};
use ferron_photons::volume::optics::{Filter, FilterKind, Opening};
use ferron_photons::volume::scene::{Eye, Scene, Sky};
use ferron_photons::volume::spectrum::develop;
use ferron_photons::volume::tracer::{Look, Tracer};
use ferron_view::spectrum::cie_1931_xyz;
use glam::{DVec3, Vec2, Vec3, dvec2, vec3};

use super::common::*;

const SIDE: u32 = 256;
const GREEN: f32 = 532.0;

/// A camera that sees nothing but an even sky.
fn camera(gpu: &GpuContext, opening: Opening, filter: Option<Filter>) -> Tracer {
    let scene = Scene {
        sky: Sky::Even(0.5),
        ..Default::default()
    };
    let mut tracer = Tracer::new(gpu, SIDE, SIDE, 64).expect("fits the limits");
    tracer.set_scene(&scene).expect("can be drawn");
    tracer.set_settings(plain());
    tracer.set_opening(Some(opening));
    tracer.set_filter(filter);
    tracer.set_laser(Some(GREEN));
    tracer
}

/// The light in the pixels of a small picture, as it is shown, over its mean.
fn grains(gpu: &GpuContext, tracer: &mut Tracer, eye: Eye) -> Vec<f64> {
    tracer.set_eye(eye);
    let shown = shown(gpu, tracer);
    let film = tracer.read(gpu).expect("reads the film");
    let light = mean(&film);
    // The film itself has no grains.
    let even = |xyz: &[f32; 3]| (f64::from(xyz[1]) / light - 1.0).abs() < 1e-4;
    assert!(film.iter().all(even));
    // A pure green is mixed with grey on the way to the screen, by the same part everywhere.
    let [_, green, _] = shown_colour(light);
    shown.iter().map(|rgb| f64::from(rgb[1]) / green).collect()
}

/// A picture after a pass, as linear Rec. 709.
fn shown(gpu: &GpuContext, tracer: &mut Tracer) -> Vec<[f32; 4]> {
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test-picture"),
        size: wgpu::Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    tracer.encode(gpu, &mut encoder);
    let view = texture.create_view(&Default::default());
    tracer.encode_picture(gpu, &mut encoder, &view, &Look::default());
    gpu.queue.submit(Some(encoder.finish()));
    read_float_texture(gpu, &texture).expect("reads the picture")
}

/// What `on_screen` in `volume_show.wgsl` does to this much light of the laser.
fn shown_colour(light: f64) -> [f64; 3] {
    let xyz = DVec3::from_array(cie_1931_xyz(GREEN.into()));
    let xyz = light * xyz / xyz.y;
    let colour = develop(Look::default().white().xyz()) * xyz;
    let least = colour.min_element();
    let share = (light / (light - least)).min(1.0);
    (DVec3::splat(light).lerp(colour, share)).to_array()
}

fn eye(pixel: f64) -> Eye {
    Eye {
        height: (f64::from(SIDE) * pixel) as f32,
        ..Eye::looking(Vec3::ZERO, Vec3::NEG_Z, 1.0)
    }
}

const LINE: Option<Filter> = Some(Filter {
    angle: 0.0,
    kind: FilterKind::Line,
});

fn round(width: f32) -> Opening {
    Opening {
        width,
        blades: 0,
        turn: 0.0,
    }
}

fn spread(light: &[f64]) -> [f64; 2] {
    let count = light.len() as f64;
    let mean = light.iter().sum::<f64>() / count;
    let square = light.iter().map(|light| (light - mean) * (light - mean));
    [mean, (square.sum::<f64>() / count).sqrt() / mean]
}

/// Pixels much smaller than a grain: brightness is spread as by Goodman, for one pattern and for two.
#[test]
fn grains_are_spread_like_the_square_of_random_waves() {
    let gpu = gpu();
    // A grain is about 0.65 mrad wide.
    let opening = round(1e-3);
    for (filter, patterns) in [(LINE, 1.0_f64), (None, 2.0)] {
        let [mut sums, mut dark, mut bright] = [0.0; 3];
        let mut squares = 0.0;
        const PLACES: u32 = 32;
        let mut tracer = camera(&gpu, opening, filter);
        for place in 0..PLACES {
            let eye = Eye {
                place: vec3(0.1 * place as f32, 0.0, 0.0),
                ..eye(0.05e-3)
            };
            let light = grains(&gpu, &mut tracer, eye);
            let part = |inside: &dyn Fn(f64) -> bool| {
                light.iter().filter(|light| inside(**light)).count() as f64 / light.len() as f64
            };
            sums += light.iter().sum::<f64>() / light.len() as f64;
            squares += light.iter().map(|light| light * light).sum::<f64>() / light.len() as f64;
            dark += part(&|light| light < 0.1);
            bright += part(&|light| light > 3.0);
        }
        let [mean, squares, dark, bright] =
            [sums, squares, dark, bright].map(|sum| sum / f64::from(PLACES));
        let contrast = (squares - mean * mean).sqrt() / mean;
        // One pattern: exp(-x). The mean of two: (1 + 2 x) exp(-2 x).
        let above = |x: f64| {
            if patterns == 1.0 {
                libm::exp(-x)
            } else {
                (1.0 + 2.0 * x) * libm::exp(-2.0 * x)
            }
        };
        println!(
            "{patterns} patterns: mean {mean:.3}, contrast {contrast:.3} ({:.3}), darker than a tenth \
             {dark:.4} ({:.4}), brighter than three times {bright:.4} ({:.4})",
            1.0 / patterns.sqrt(),
            1.0 - above(0.1),
            above(3.0)
        );
        assert!((mean - 1.0).abs() < 0.02);
        assert!((contrast * patterns.sqrt() - 1.0).abs() < 0.04);
        assert!((dark - 1.0 + above(0.1)).abs() < 0.01);
        assert!((bright - above(3.0)).abs() < 0.008);
    }
}

/// Larger pixels see several grains, and have the contrast that follows from the opening. That holds too for
/// so many grains that the shader can't look at each.
#[test]
fn contrast_follows_the_size_of_a_pixel() {
    let gpu = gpu();
    for (width, blades) in [(0.3e-3, 0), (1e-3, 0), (1e-3, 6), (3e-3, 0), (10e-3, 5)] {
        let opening = Opening {
            blades,
            ..round(width)
        };
        for filter in [LINE, None] {
            let mut tracer = camera(&gpu, opening, filter);
            let [mean, found] = spread(&grains(&gpu, &mut tracer, eye(0.8e-3)));
            let pixel = Vec2::splat(0.8e-3);
            let right = opening.contrast(GREEN.into(), pixel, filter.is_some());
            println!(
                "{:.1} mm, {blades} blades: contrast {found:.4}, should be {right:.4}, mean {mean:.4}",
                1e3 * width
            );
            assert!((found / right - 1.0).abs() < 0.04);
            assert!((mean - 1.0).abs() < 0.02);
        }
    }
}

/// How alike the light at two places is falls off like the picture of a star (Goodman 2007, section 4.4).
#[test]
fn grains_are_as_large_as_the_blur_of_the_opening() {
    let gpu = gpu();
    let pixel = 0.12e-3;
    let opening = round(1e-3);
    let side = SIDE as usize;
    let mut found = [0.0; 10];
    let mut tracer = camera(&gpu, opening, LINE);
    const PLACES: u32 = 12;
    for place in 0..PLACES {
        let eye = Eye {
            place: vec3(0.0, 0.1 * place as f32, 0.0),
            ..eye(pixel)
        };
        let light = grains(&gpu, &mut tracer, eye);
        for (apart, sum) in found.iter_mut().enumerate() {
            let pairs = (0..side * (side - apart)).map(|at| {
                let (x, y) = (at % (side - apart), at / (side - apart));
                (light[y * side + x] - 1.0) * (light[y * side + x + apart] - 1.0)
            });
            *sum += pairs.sum::<f64>() / (side * (side - apart)) as f64 / f64::from(PLACES);
        }
    }
    let middle = opening.strength(GREEN.into(), dvec2(0.0, 0.0));
    let mut worst: f64 = 0.0;
    for (apart, sum) in found.iter().enumerate() {
        let far = pixel * apart as f64;
        let right = opening.strength(GREEN.into(), dvec2(far, 0.0)) / middle;
        let found = sum / found[0];
        println!(
            "{:.2} mrad apart: alike by {found:.3}, should be {right:.3}",
            1e3 * far
        );
        worst = worst.max((found - right).abs());
    }
    assert!(worst < 0.05);
}

/// All light has the colour of the laser and is as bright as it was, in a live film as well.
#[test]
fn a_laser_has_one_colour() {
    let gpu = gpu();
    let scene = Scene {
        sky: Sky::Even(0.5),
        ..Default::default()
    };
    for length in [450.0, GREEN, 650.0] {
        let mut tracer = Tracer::new(&gpu, 16, 16, 64).expect("fits the limits");
        tracer.set_scene(&scene).expect("can be drawn");
        tracer.set_eye(eye(1e-3));
        tracer.set_settings(plain());
        tracer.set_laser(Some(length));
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        tracer.encode(&gpu, &mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
        let [x, y, z] = tracer.read(&gpu).expect("reads the film")[0].map(f64::from);
        let right = DVec3::from_array(cie_1931_xyz(length.into()));
        println!("{length} nm: {x:.4} {y:.4} {z:.4}");
        assert!((y - 0.5).abs() < 1e-3);
        assert!(
            (DVec3::new(x, y, z) / y - right / right.y)
                .abs()
                .max_element()
                < 1e-3 * right.max_element() / right.y
        );
    }
}
