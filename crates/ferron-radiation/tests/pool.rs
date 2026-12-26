//! The glow around the fuel of a reactor: where it starts, and what a camera sees of it.

use ferron_gpu::{GpuContext, Way, read_buffer, wgpu};
use ferron_radiation::{
    Body, Eye, Fate, Finish, Glow, Light, LightSettings, Matter, Pool, PoolRenderer, Pulse,
    Scenery, Sensor, Source, Thing, clean_water, gammas_a_second,
};

/// Cells of the grids in [`Glow::density`].
const FINE: usize = 96 * 96 * 160;
const COARSE: usize = 44 * 160;

#[test]
fn light_starts_where_the_electrons_are() {
    let pool = Pool::triga();
    let space = pool.space().expect("the sizes are fine");
    let mut glow = Glow::new(pool);
    let ledger = glow.follow(&space, 60_000, 1).expect("the cuts are fine");
    let each = glow.photons / glow.gammas as f64;
    println!(
        "{each:.1} photons for each gamma ray, energy off by {:.1e}",
        ledger.off() / ledger.started
    );
    assert!((ledger.off() / ledger.started).abs() < 1e-12);

    // Nothing gets lost on the grid with rings.
    let density = glow.density();
    let ring = |i: usize| {
        let (ring, wide, high) = ((i % 44) as f64, 0.0225, 3.6 / 160.0);
        std::f64::consts::PI * wide * wide * (2.0 * ring + 1.0) * high
    };
    let all: f64 = density[FINE..FINE + COARSE]
        .iter()
        .enumerate()
        .map(|(i, v)| f64::from(*v) * ring(i))
        .sum();
    println!("{all:.1} on the grid");
    assert!((all / each - 1.0).abs() < 1e-3);

    // Further away gamma rays get fewer, by a factor and by the square of the distance. What is left of
    // those that never met anything is a lower limit, and that of those with twice as much an upper one.
    let around = |radius: f64| {
        let rings = (radius / 0.0225) as usize;
        let layers = 75..85;
        let count = layers.len() as f64;
        layers
            .map(|z| f64::from(density[FINE + rings + 44 * z]))
            .sum::<f64>()
            / count
    };
    let (near, far) = (around(0.35), around(0.75));
    println!("{near:.2} at 35 cm and {far:.2} at 75 cm in a cubic metre");
    assert!(near / far > 4.0 && near / far < 60.0);

    // Again gives the same, and in two parts too.
    let mut again = Glow::new(pool);
    again.follow(&space, 60_000, 1).expect("the cuts are fine");
    assert_eq!(density, again.density());
}

/// The light that comes to a place in the pool from everywhere, by the camera and by photons that start
/// everywhere and fly on until they are gone.
#[test]
fn a_camera_sees_what_photons_bring() {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let pool = Pool::triga();
    let nm = 500.0;
    let albedo = [0.55_f32, 0.6, 0.5, 0.35];
    let place = [0.55, 0.1, 0.35];

    // As much light from every bit of water up to 1.8 m, and an eye for one colour.
    let one = |wave: f64| {
        if (wave - nm).abs() < 2.6 {
            [1.0; 3]
        } else {
            [0.0; 3]
        }
    };
    let mut renderer = PoolRenderer::new(&gpu, pool, one, |sum| sum).expect("water is fine");
    renderer.bounces = 40;
    renderer.albedo = albedo;
    let density = vec![1.0; FINE + COARSE];
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    renderer.light(&gpu, &mut encoder, &density);
    gpu.queue.submit(Some(encoder.finish()));
    let mut fluence = 0.0;
    for axis in 0..3 {
        for side in [-1.0_f32, 1.0] {
            let unit =
                |i: usize| -> [f32; 3] { std::array::from_fn(|k| f32::from(u8::from(k == i))) };
            let eye = Eye {
                at: place.map(|v| v as f32),
                ahead: unit(axis).map(|v| v * side),
                right: unit((axis + 1) % 3),
                up: unit((axis + 2) % 3),
            };
            let size = 32;
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let picture = renderer
                .encode(&gpu, &mut encoder, eye, [size; 2], 48)
                .clone();
            gpu.queue.submit(Some(encoder.finish()));
            for (i, value) in read_reds(&gpu, &picture).into_iter().enumerate() {
                let at = [i as u32 % size, i as u32 / size]
                    .map(|v| (f64::from(v) + 0.5) / f64::from(size) * 2.0 - 1.0);
                let far = 1.0 + at[0] * at[0] + at[1] * at[1];
                let angle = 4.0 / f64::from(size * size) / (far * far.sqrt());
                fluence += f64::from(value) * angle;
            }
        }
    }

    // The same with photons, and a small ball that counts all it meets.
    let water = Matter::water();
    let air = Matter::air(1.2e-3);
    let mut things = vec![Thing {
        // The pool and the air above it.
        body: Body::tube(0, pool.radius, 4.0).at([0.0, 0.0, pool.floor + 4.0]),
        outside: None,
        finish: 0,
    }];
    let mut add = |body: Body, outside, finish| {
        things.push(Thing {
            body,
            outside: Some(outside),
            finish,
        });
    };
    let top = pool.floor + 8.0;
    add(
        Body::tube(1, pool.radius, 0.5 * (top - pool.surface)).at([
            0.0,
            0.0,
            0.5 * (top + pool.surface),
        ]),
        0,
        1,
    );
    // Nothing comes back from the hall.
    add(
        Body::tube(1, pool.radius - 1e-3, 0.1).at([0.0, 0.0, pool.surface + 0.2]),
        1,
        2,
    );
    let [radius, far, half] = pool.plate;
    for side in [-1.0, 1.0] {
        add(Body::tube(0, radius, half).at([0.0, 0.0, side * far]), 0, 4);
    }
    // Rods don't go through the plates here: they end at them, and go on above and below.
    let (rod, long) = (pool.rod[1], pool.half[2]);
    for (i, [x, y]) in pool.rods().into_iter().enumerate() {
        let gap = 1e-4;
        let inner = far - half - gap;
        add(Body::tube(0, rod, inner).at([x, y, 0.0]), 0, 3);
        let end = 0.5 * (long - far - half - gap);
        for side in [-1.0, 1.0] {
            add(
                Body::tube(0, rod, end).at([x, y, side * (long - end)]),
                0,
                3,
            );
        }
        let (thin, high) = if [8, 12, 16].contains(&i) {
            (0.011, 0.5 * (pool.surface - long))
        } else {
            (0.007, 0.025)
        };
        add(
            Body::tube(0, thin, high - gap).at([x, y, long + high]),
            0,
            3,
        );
    }
    let ball = 0.07;
    add(Body::ball(0, ball).at(place), 0, 5);
    let scenery = Scenery {
        matters: vec![water, air],
        things,
        finishes: vec![
            Finish::Matte(albedo[2]),
            Finish::Clear,
            Finish::Matte(0.0),
            Finish::Matte(albedo[0]),
            Finish::Matte(albedo[1]),
            Finish::Sensor(Sensor::perfect()),
        ],
        flat: false,
    };
    let settings = LightSettings {
        piece: 1 << 20,
        ..LightSettings::default()
    };
    let mut light = Light::new(&gpu, Way::Tree, &scenery, settings).expect("the scenery is fine");
    let mut dice = ferron_radiation::Dice::new(5, 5);
    let (mut sources, mut tries) = (vec![], 0_u32);
    const COUNT: u32 = 250;
    while sources.len() < 14_000 {
        let at = [
            (2.0 * dice.roll() - 1.0) * pool.radius,
            (2.0 * dice.roll() - 1.0) * pool.radius,
            pool.floor + dice.roll() * (1.8 - pool.floor),
        ];
        if at[0] * at[0] + at[1] * at[1] >= pool.radius * pool.radius {
            continue;
        }
        tries += 1;
        if scenery.things[3..]
            .iter()
            .all(|thing| !thing.body.contains(at))
        {
            sources.push(Source::lamp(0, at, 0.0, nm, COUNT));
        }
    }
    let tally = light.follow(&gpu, &sources).expect("there is room");
    let seen = f64::from(tally.seen.iter().sum::<u32>());
    let volume = std::f64::consts::PI * pool.radius * pool.radius * (1.8 - pool.floor);
    let started = f64::from(tries) * f64::from(COUNT) / volume;
    let expected = seen / (std::f64::consts::PI * ball * ball) / started;
    println!(
        "light at a place: {fluence:.4} by the camera, {expected:.4} by {seen} photons (±{:.4}), fates {:?}",
        expected / seen.sqrt(),
        tally.fates
    );
    assert_eq!(tally.fates[Fate::Tired as usize], 0);
    // The ball takes some light away that would come back, and Rayleigh scattering is only in one.
    assert!((fluence / expected - 1.0).abs() < 0.03);
    assert!(clean_water(nm).rayleigh < 0.003);
}

/// The first of four halves in each pixel.
fn read_reds(gpu: &GpuContext, picture: &wgpu::Texture) -> Vec<f32> {
    let (width, height) = (picture.width(), picture.height());
    let row = (width * 8).next_multiple_of(256);
    let buffer = gpu.storage_buffer("picture", row * height / 4);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        picture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        picture.size(),
    );
    gpu.queue.submit(Some(encoder.finish()));
    let words: Vec<u32> =
        read_buffer(gpu, &buffer, (row * height / 4) as usize).expect("read the picture");
    words
        .chunks(row as usize / 4)
        .flat_map(|row| {
            row.iter()
                .step_by(2)
                .take(width as usize)
                .map(|v| half(v & 0xffff))
        })
        .collect()
}

fn half(bits: u32) -> f32 {
    let (exponent, part) = ((bits >> 10) & 31, bits & 1023);
    if exponent == 0 {
        return part as f32 / 16_777_216.0;
    }
    f32::from_bits((exponent + 112) << 23 | part << 13)
}

#[test]
fn a_pulse_ends_by_itself() {
    let pool = Pool::triga();
    let pulse = Pulse::new(1.0, pool.fuel());
    // Solve the equations of the model in small steps: the power rises by the reactivity, and that falls
    // with the heat.
    let step = 1e-6;
    let (mut power, mut heat, mut most, mut wide) = (1e3, 0.0, 0.0_f64, 0.0);
    let limit = pulse.energy();
    while heat < 0.99 * limit {
        let rise = pulse.rise * (1.0 - 2.0 * heat / limit);
        power *= 1.0 + step * rise;
        heat += step * power;
        most = most.max(power);
        if power > 0.5 * pulse.most {
            wide += step;
        }
    }
    println!(
        "{:.0} kg of fuel: {:.0} MW for {:.1} ms and {:.1} MJ, in small steps {:.0} MW for {:.1} ms",
        pool.fuel(),
        pulse.most * 1e-6,
        pulse.width() * 1e3,
        pulse.energy() * 1e-6,
        most * 1e-6,
        wide * 1e3
    );
    assert!((most / pulse.most - 1.0).abs() < 2e-3);
    assert!((wide / pulse.width() - 1.0).abs() < 2e-3);
    assert!((pulse.at(0.5 * pulse.width()) / pulse.most - 0.5).abs() < 1e-9);
    // 250 kW are 7.8e15 fissions a second, with nearly seven gamma rays each.
    let rate = gammas_a_second(250e3);
    println!("{rate:.3e} gamma rays a second at 250 kW");
    assert!((rate / 7.8e15 - 6.96).abs() < 0.05);
}
