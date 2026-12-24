//! Live pictures against the film that they stand for.

use ferron_gpu::{GpuContext, block_on, read_float_texture};
use ferron_photons::volume::presets::PresetId;
use ferron_photons::volume::tracer::{Look, TraceSettings, Tracer};
use ferron_photons::volume::{LiveFilm, Pacer};

const SIZE: [u32; 2] = [96, 64];
const PATHS: u32 = 1 << 14;
/// Width of the blocks of pixels that are compared.
const BLOCK: usize = 16;

fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// The averages of blocks of pixels.
fn blocks(pixels: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let [wide, high] = SIZE.map(|side| side as usize / BLOCK);
    let mut sums = vec![[0.0; 3]; wide * high];
    for (index, pixel) in pixels.iter().enumerate() {
        let (x, y) = (index % SIZE[0] as usize, index / SIZE[0] as usize);
        let sum = &mut sums[y / BLOCK * wide + x / BLOCK];
        for i in 0..3 {
            sum[i] += pixel[i] / (BLOCK * BLOCK) as f32;
        }
    }
    sums
}

/// The mean of many live pictures is the picture that the film shows, but for the few percent that
/// the colours may be off. That is so although each has only four wavelengths.
#[test]
fn live_pictures_add_up_to_the_film() {
    const PICTURES: u32 = 60;
    let gpu = gpu();
    let mut pacer = Pacer::new(&gpu, 100.0);
    for id in [
        PresetId::Room,
        PresetId::Balls,
        PresetId::Metals,
        PresetId::Pool,
    ] {
        let world = id.build();
        let settings = TraceSettings {
            bounces: world.bounces,
            radius: world.radius,
            ..TraceSettings::default()
        };
        let look = Look {
            exposure: world.exposure,
            white: world.white,
            chosen: None,
        };
        let set = |tracer: &mut Tracer| {
            tracer.set_scene(&world.scene).expect("can be drawn");
            tracer.set_settings(settings);
            tracer.set_eye(world.eye());
        };

        let mut film = Tracer::new(&gpu, SIZE[0], SIZE[1], PATHS).expect("fits the limits");
        set(&mut film);
        while film.passes() < 6 * PICTURES {
            pacer.pass(&gpu, &mut film).expect("the work ends");
        }
        let white = look.white().xyz().as_vec3().to_array();
        let film: Vec<[f32; 3]> = film
            .read(&gpu)
            .expect("reads the film")
            .iter()
            .map(|xyz| std::array::from_fn(|i| xyz[i] / white[i]))
            .collect();

        let mut live = LiveFilm::new(&gpu, SIZE, PATHS).expect("fits the limits");
        set(live.tracer());
        let mut mean = vec![[0.0; 3]; film.len()];
        for _ in 0..PICTURES {
            assert!(live.is_whole());
            live.picture(&gpu, &mut pacer, &look)
                .expect("the work ends");
            let picture = read_float_texture(&gpu, live.light()).expect("reads it");
            for (mean, pixel) in mean.iter_mut().zip(&picture) {
                for i in 0..3 {
                    mean[i] += pixel[i] / PICTURES as f32;
                }
            }
        }

        // The middle one, because the sun glitters on the water, and that needs ages to even out.
        let mut off: Vec<f32> = blocks(&mean)
            .iter()
            .zip(&blocks(&film))
            .flat_map(|(live, film)| {
                let bright = film.iter().sum::<f32>() / 3.0;
                [0, 1, 2].map(|i| (live[i] - film[i]) / bright)
            })
            .collect();
        off.sort_by(f32::total_cmp);
        let middle = off[off.len() / 2];
        let (low, high) = (off[off.len() / 10], off[off.len() * 9 / 10]);
        println!(
            "{}: blocks are {:+.2}% brighter, most of them {:+.2}% to {:+.2}%",
            id.slug(),
            100.0 * middle,
            100.0 * low,
            100.0 * high
        );
        assert!(middle.abs() < 0.02, "{}", id.slug());
        assert!(-0.08 < low && high < 0.08, "{}", id.slug());
    }
}

/// On a device of another program, and after an error, live pictures are the same as always.
#[test]
fn live_pictures_need_only_the_published_limits() {
    let own = gpu();
    let (device, queue) = block_on(own.adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: LiveFilm::required_limits(SIZE, PATHS),
        ..Default::default()
    }))
    .expect("lavapipe meets the published limits");
    let host = GpuContext::from_wgpu(own.instance.clone(), own.adapter.clone(), device, queue);
    let second = |gpu: &GpuContext, first: [u32; 2]| {
        let mut pacer = Pacer::new(gpu, 100.0);
        let world = PresetId::Prism.build();
        let look = Look::default();
        let mut live = LiveFilm::new(gpu, first, PATHS).expect("fits the limits");
        live.tracer().set_scene(&world.scene).expect("can be drawn");
        live.tracer().set_eye(world.eye());
        live.picture(gpu, &mut pacer, &look).expect("the work ends");
        assert!(live.resize(gpu, SIZE, u32::MAX / 6).is_err());
        assert_eq!(live.size(), first);
        live.resize(gpu, SIZE, PATHS).expect("fits the limits");
        live.picture(gpu, &mut pacer, &look).expect("the work ends");
        assert_eq!(live.size(), SIZE);
        read_float_texture(gpu, live.light()).expect("reads it")
    };
    let right = second(&own, SIZE);
    assert!(right.iter().any(|pixel| pixel[1] > 0.1));
    assert!(right == second(&host, SIZE), "the device matters");
    assert!(
        right == second(&own, [48, 32]),
        "something of the smaller picture is left"
    );
}
