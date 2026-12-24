//! Pictures measured on lavapipe. Each test prints what it finds, so `cargo test -- --nocapture`
//! shows how far off things are.

use std::f64::consts::PI;

use super::*;
use crate::solar::{BODY_NEPTUNE, BODY_SATURN, BODY_URANUS, BODY_VENUS};
use crate::volume::almanac::{Almanac, light_time, seen_from};
use crate::volume::bodies::{on_map, on_surface, turn_of};
use crate::volume::eclipses::center_of_shadow;
use crate::volume::{Camera, Date, Moment};

fn lavapipe() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

fn almanac(date: &str) -> Almanac {
    let mut almanac = Almanac::new();
    almanac
        .go_to(Moment::from(date.parse::<Date>().expect("a date")))
        .expect("no collision");
    almanac
}

const PLAIN: Look = Look {
    stars: 0.0,
    glare: 0.0,
    corona: false,
    dust: Dust(0.005),
    steps: 16,
};

/// Bodies without spots, which are as bright as they were measured to be.
fn paint(gpu: &GpuContext, picture: &mut Picture) {
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("white"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: BODIES as u32,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    gpu.queue.write_texture(
        texture.as_image_copy(),
        &[255; 4 * BODIES],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        texture.size(),
    );
    picture.pictures = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    picture.bright = std::array::from_fn(disc_brightness);
    picture.groups.draw = draw_group(
        gpu,
        &picture.draw,
        &picture.frame,
        &picture.bodies,
        &picture.tables,
        &picture.film,
        &picture.pictures,
        &picture.sampler,
    );
}

/// The film after some samples, with rows of pixels from the top.
fn film_of(gpu: &GpuContext, picture: &mut Picture, view: &View, samples: u32) -> Vec<[f32; 4]> {
    picture.show(view, &PLAIN);
    while picture.samples() < samples {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        picture.encode(gpu, &mut encoder, u32::MAX);
        gpu.queue.submit(Some(encoder.finish()));
    }
    picture.read(gpu).expect("the film can be read")
}

fn new_picture(gpu: &GpuContext, size: [u32; 2]) -> Picture {
    Picture::new(gpu, size[0], size[1]).expect("lavapipe meets the limits")
}

/// The solid angle of each pixel, and the direction through its middle.
fn pixels(camera: &Camera, size: [u32; 2]) -> impl Iterator<Item = (f64, DVec3)> {
    let [width, height] = size.map(f64::from);
    let half = camera.half(width / height);
    let camera = *camera;
    (0..size[1]).flat_map(move |y| {
        (0..size[0]).map(move |x| {
            let across = (2.0 * (f64::from(x) + 0.5) / width - 1.0) * half.x;
            let up = (1.0 - 2.0 * (f64::from(y) + 0.5) / height) * half.y;
            let ray = camera.ahead + camera.right * across + camera.up * up;
            let long = ray.length();
            let area = 4.0 * half.x * half.y / (width * height) / (long * long * long);
            (area, ray / long)
        })
    })
}

/// Light that arrives from the whole picture, against a white surface at the distance of the
/// Earth: green, and the solid angle of what isn't empty sky.
fn light_and_size(film: &[[f32; 4]], camera: &Camera, size: [u32; 2]) -> (f64, f64) {
    film.iter().zip(pixels(camera, size)).fold(
        (0.0, 0.0),
        |(light, covered), (pixel, (area, _))| {
            (
                light + f64::from(pixel[1]) * area / PI,
                covered + (1.0 - f64::from(pixel[3])) * area,
            )
        },
    )
}

/// A camera that sees a body from a side, for which it fills the picture. `side` is an angle in
/// degrees between the Sun and the camera, from the body.
fn camera_beside(almanac: &Almanac, body: usize, side: f64, distance: f64) -> Camera {
    let places = almanac.places();
    let to_sun = (places[BODY_SUN].at - places[body].at).normalize();
    let across = DVec3::Z.cross(to_sun).normalize();
    let (sin, cos) = libm::sincos(side.to_radians());
    let place = places[body].at + (to_sun * cos + across * sin) * distance;
    let field = 2.3 * libm::asin(RADII[body][0] / distance);
    Camera::at(place, seen_from(&places[body], place), DVec3::Z, field)
}

#[test]
fn the_sun_has_its_size_and_its_light() {
    let gpu = lavapipe();
    let almanac = almanac("2026-01-03T17:16:00");
    let size = [240, 240];
    for body in [BODY_EARTH, BODY_NEPTUNE] {
        let place = almanac.places()[body].at + DVec3::new(0.0, 0.0, 500_000.0);
        let sun = almanac.places()[BODY_SUN].at;
        let distance = (sun - place).length();
        let field = 2.3 * RADII[BODY_SUN][0] / distance;
        let view = View::new(&almanac, Camera::at(place, sun, DVec3::Z, field));
        let film = film_of(&gpu, &mut new_picture(&gpu, size), &view, 16);
        let (light, covered) = light_and_size(&film, &view.camera, size);
        let radius = libm::acos(1.0 - covered / (2.0 * PI)).to_degrees() * 3600.0;
        let right = view.size_of(BODY_SUN).to_degrees() * 3600.0;
        let expected = (AU_KM / distance) * (AU_KM / distance);
        println!(
            "from body {body}: radius {radius:.3}\" (exact {right:.3}\"), light {light:.6} (exact \
             {expected:.6})"
        );
        assert!((radius / right - 1.0).abs() < 3e-4);
        assert!((light / expected - 1.0).abs() < 2e-3);
    }
}

#[test]
fn phases_have_the_right_shape_and_brightness() {
    let gpu = lavapipe();
    let almanac = almanac("2026-06-01T00:00:00");
    let size = [400, 400];
    let mut picture = new_picture(&gpu, size);
    paint(&gpu, &mut picture);
    for body in [BODY_VENUS, BODY_URANUS, BODY_MOON] {
        for side in [2.0, 60.0, 90.0, 120.0, 150.0] {
            let camera = camera_beside(&almanac, body, side, 3000.0 * RADII[body][0]);
            let mut view = View::new(&almanac, camera);
            // Light of the neighbours would reach the dark side.
            view.bodies[body].glow = None;
            view.bodies[body].blockers.clear();
            let film = film_of(&gpu, &mut picture, &view, 6);
            let (light, covered) = light_and_size(&film, &view.camera, size);
            let lit: f64 = film
                .iter()
                .zip(pixels(&view.camera, size))
                .filter(|(pixel, _)| pixel[1] > 0.0)
                .map(|(pixel, (area, _))| (1.0 - f64::from(pixel[3])) * area)
                .sum();
            let (lit, phase) = (lit / covered, view.phase_of(body));
            let (sin, cos) = libm::sincos(phase);
            // The Sun is a disc and lights a little more than half.
            let exact =
                0.5 * (1.0 + cos) + 0.5 * sin * RADII[BODY_SUN][0] / view.bodies[body].sun.length();
            let light = light / view.light_of(body);
            println!(
                "body {body} at {:.1} degrees: lit {lit:.4} (exact {exact:.4}), light {light:.4} \
                 of the formula",
                phase.to_degrees(),
            );
            // Uranus is flat, and the formulas are for balls.
            let flat = body == BODY_URANUS;
            assert!((lit - exact).abs() < if flat { 0.011 } else { 0.004 });
            assert!((light - 1.0).abs() < if flat { 0.03 } else { 0.004 });
        }
    }
}

/// Where a ray from the camera meets the Earth, as latitude and longitude.
fn on_the_earth(view: &View, ray: DVec3) -> Option<[f64; 2]> {
    let seen = &view.bodies[BODY_EARTH];
    let [wide, tall] = RADII[BODY_EARTH];
    let radii = DVec3::new(wide, wide, tall);
    let back = seen.turn.transpose();
    let (from, ray) = (back * -seen.away / radii, back * ray / radii);
    let (a, b, c) = (
        ray.length_squared(),
        from.dot(ray),
        from.length_squared() - 1.0,
    );
    let root = b * b - a * c;
    (root > 0.0).then(|| {
        let along = (-b - libm::sqrt(root)) / a;
        on_map(BODY_EARTH, (from + ray * along) * radii)
    })
}

fn kilometres(a: [f64; 2], b: [f64; 2]) -> f64 {
    let place = |[latitude, longitude]: [f64; 2]| on_surface(BODY_EARTH, latitude, longitude, 0.0);
    place(a).distance(place(b))
}

/// The shadow in the picture against the middle of the path, which is tested against NASA's.
#[test]
fn the_shadow_of_the_moon_falls_on_the_right_places() {
    let gpu = lavapipe();
    let size = [160, 160];
    let mut picture = new_picture(&gpu, size);
    paint(&gpu, &mut picture);
    let cases = [
        ("1999-08-11T11:03:00", "Romania"),
        ("2024-04-08T18:18:00", "Mexico"),
        ("2026-08-12T17:46:00", "Iceland"),
    ];
    for (date, name) in cases {
        let almanac = almanac(date);
        let moment = almanac.moment();
        let places = almanac.places();
        let right = center_of_shadow(&places, moment).expect("the axis meets the Earth");
        // From above, not quite in the middle, with 9 km for each pixel.
        let turn = turn_of(BODY_EARTH, moment);
        let ground = places[BODY_EARTH].at
            + turn * on_surface(BODY_EARTH, right[0] + 0.5, right[1] - 1.0, 0.0);
        let to_sun = (places[BODY_SUN].at - ground).normalize();
        let camera = Camera::at(ground + to_sun * 40_000.0, ground, DVec3::Z, 0.036);
        let view = View::new(&almanac, camera);
        let mut without = view.clone();
        without.bodies[BODY_EARTH].blockers.clear();
        let dark = film_of(&gpu, &mut picture, &view, 8);
        let bright = film_of(&gpu, &mut picture, &without, 8);
        // Seen from the Sun, the shadow is round.
        let (mut sum, mut all) = (DVec3::ZERO, 0.0);
        for ((a, b), (area, ray)) in dark.iter().zip(&bright).zip(pixels(&camera, size)) {
            if a[1] < 0.012 * b[1] {
                sum += ray * area;
                all += area;
            }
        }
        let found = on_the_earth(&view, sum).expect("it is on the Earth");
        let off = kilometres(found, right);
        let radius = libm::sqrt(all / PI) * 40_000.0;
        println!(
            "{name}: {radius:.0} km dark around {:.3}, {:.3}, {off:.1} km from the axis at {:.3}, \
             {:.3}",
            found[0], found[1], right[0], right[1]
        );
        assert!(off < 4.0);
    }
}

/// The ring of light around the Earth, drawn with bent rays in three colours, has to be as bright
/// as the light that falls on the Moon by the theory with a whole spectrum.
#[test]
fn the_ring_around_the_earth_lights_the_moon() {
    let gpu = lavapipe();
    let almanac = almanac("2026-03-03T11:33:00");
    let places = almanac.places();
    let earth = places[BODY_EARTH].at;
    let along = (earth - places[BODY_SUN].at).normalize();
    let across = along.any_orthonormal_vector();
    let (sun, moon) = ((earth - places[BODY_SUN].at).length(), 380_000.0);
    let table = Shadow::new(sun, moon, PLAIN.dust);
    let size = [240, 240];
    let mut picture = new_picture(&gpu, size);
    for away in [0.0, 1500.0, 3000.0] {
        let place = earth + along * moon + across * away;
        let camera = Camera::at(place, earth, DVec3::Z, 0.036);
        let view = View::new(&almanac, camera);
        let film = film_of(&gpu, &mut picture, &view, 64);
        let mut light = [0.0; 3];
        for (pixel, (area, _)) in film.iter().zip(pixels(&camera, size)) {
            for (sum, part) in light.iter_mut().zip(pixel) {
                *sum += f64::from(*part) * area / PI;
            }
        }
        let right = table.at(away);
        let part: [f64; 2] = std::array::from_fn(|c| light[c] / right[c]);
        println!(
            "{away:.0} km from the axis: {:.3e} of sunlight in red, {:.3} and {:.3} of the theory \
             in red and green",
            light[0], part[0], part[1]
        );
        // The Earth is flat at the poles, and the light that the air scatters comes on top.
        assert!((part[0] - 1.06).abs() < 0.04 && (part[1] - 1.12).abs() < 0.08);
    }
}

/// From one metre above the ground to far away, and at the end of the solar system, the edge of a
/// body is where it should be.
#[test]
fn nothing_shakes_close_to_the_ground() {
    let gpu = lavapipe();
    let almanac = almanac("2026-06-01T00:00:00");
    let size = [64, 256];
    let mut picture = new_picture(&gpu, size);
    for (body, height) in [
        (BODY_MOON, 0.001),
        (BODY_MOON, 0.1),
        (BODY_MOON, 100.0),
        (BODY_NEPTUNE, 0.1),
        (BODY_NEPTUNE, 1e6),
    ] {
        let radius = RADII[body][0];
        let turn = turn_of(body, almanac.moment());
        // Bodies are flat, but seen from above a pole one of them is round.
        let up = turn.z_axis;
        let tall = RADII[body][1];
        // The light is on its way for some seconds, and the body moves on.
        let away = up * (tall + height);
        let place = almanac.places()[body].after(-light_time(height)) + away;
        // The angle below the horizon at which the ground begins.
        let eye = (tall + height) / tall;
        let slope = libm::sqrt((height / tall) * (eye + 1.0)) * tall / radius;
        let dip = libm::atan(slope);
        let field = 0.2 * dip.min(0.5 * PI - dip);
        let ahead = up.any_orthonormal_vector();
        let pixel = field / 256.0;
        let camera = Camera::new(place, ahead, up, field).turned(0.0, -dip + 0.3 * pixel);
        let film = film_of(&gpu, &mut picture, &View::new(&almanac, camera), 16);
        // How much of the middle column is ground.
        let ground: f64 = (0..256)
            .map(|y| 1.0 - f64::from(film[y * 64 + 32][3]))
            .sum::<f64>()
            / 256.0;
        println!(
            "body {body} from {height} km: the horizon is {:.4} pixels off",
            (ground - 0.5) * 256.0 + 0.3
        );
        assert!(((ground - 0.5) * 256.0 + 0.3).abs() < 0.15);
    }
}

/// What one sees through Saturn's rings from above is what Cassini measured.
#[test]
fn stars_shine_through_the_rings() {
    let gpu = lavapipe();
    let almanac = almanac("2016-04-25T00:00:00");
    let size = [320, 320];
    let mut picture = new_picture(&gpu, size);
    let saturn = almanac.places()[BODY_SATURN].at;
    let turn = turn_of(BODY_SATURN, almanac.moment());
    let pole = turn.z_axis;
    let depths = ring_depths();
    // Above a place in the rings, straight down and at an angle.
    for (radius, tilt) in [(105_000.0, 0.0), (119_800.0, 0.0), (130_000.0, 60.0_f64)] {
        let target = saturn + turn.x_axis * radius;
        let (sin, cos) = libm::sincos(tilt.to_radians());
        let place = target + (pole * cos + turn.y_axis * sin) * 200_000.0;
        let camera = Camera::at(place, target, turn.x_axis, 0.02);
        let film = film_of(&gpu, &mut picture, &View::new(&almanac, camera), 16);
        let (mut seen, mut right, mut count) = (0.0, 0.0, 0.0);
        for (pixel, (_, ray)) in film.iter().zip(pixels(&camera, size)) {
            let along = (saturn - place).dot(pole) / ray.dot(pole);
            let away = (place + ray * along - saturn).length();
            let step = (away - RINGS[0]) / (RINGS[1] - RINGS[0]) * (RING_ENTRIES - 1) as f64;
            let depth = depths[step as usize]
                + (depths[step as usize + 1] - depths[step as usize]) * step.fract();
            seen += f64::from(pixel[3]);
            right += libm::exp(-depth / ray.dot(pole).abs());
            count += 1.0;
        }
        println!(
            "{radius} km from the middle: {:.4} of the light, by the table {:.4}",
            seen / count,
            right / count
        );
        assert!((seen - right).abs() < 0.004 * count);
    }
}

#[test]
fn pictures_repeat_whatever_the_pieces_are() {
    let gpu = lavapipe();
    let almanac = almanac("1999-08-11T11:03:00");
    let size = [150, 90];
    let view = View::new(
        &almanac,
        camera_beside(&almanac, BODY_EARTH, 20.0, 45_000.0),
    );
    let take = |picture: &mut Picture, pixels: u32, seed: u32| {
        picture.set_seed(seed);
        picture.show(&view, &PLAIN);
        let (mut pieces, mut whole) = (0, 0);
        while picture.samples() < 3 {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            // Two pieces for a submission must not mix up their settings.
            for _ in 0..2 {
                if picture.samples() < 3 {
                    let piece = picture.encode(&gpu, &mut encoder, pixels);
                    pieces += 1;
                    whole += u32::from(piece.whole);
                }
            }
            gpu.queue.submit(Some(encoder.finish()));
        }
        assert_eq!(whole, 3);
        (picture.read(&gpu).expect("the film can be read"), pieces)
    };
    let mut picture = new_picture(&gpu, [40, 40]);
    picture
        .resize(&gpu, size[0], size[1])
        .expect("lavapipe meets the limits");
    let (one, pieces) = take(&mut picture, u32::MAX, 1);
    assert_eq!(pieces, 3);
    let (cut, pieces) = take(&mut picture, 2000, 1);
    assert!(pieces > 15, "{pieces}");
    assert!(one == cut, "the size of a piece matters");
    assert!(one == take(&mut new_picture(&gpu, size), 5000, 1).0);
    assert!(one != take(&mut picture, u32::MAX, 2).0);
}

#[test]
fn tables_fit() {
    assert_eq!(table_rows().len(), PLACES.end);
    assert_eq!(ring_depths().len(), RING_ENTRIES);
    // White stars are bluer than the Sun, and red ones redder.
    assert!(star_colour(0.0)[2] > 1.2 && star_colour(1.8)[0] > 1.5);
    let sun = star_colour(0.65);
    assert!(sun.iter().all(|part| (part - 1.0).abs() < 0.03), "{sun:?}");
    assert!(star_rows().len() > 3000);
}
