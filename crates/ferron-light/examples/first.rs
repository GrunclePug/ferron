//! The smallest game: a lamp, a glass ball that rolls, and light. It writes the last picture to a PNG file.
//!
//!     cargo run --release -p ferron-light --example first -- first.png

use std::path::Path;

use ferron_denoise::{Denoiser, Frame, halton};
use ferron_gpu::{GpuContext, read_rgba8_texture};
use ferron_light::glam::{Affine3A, Vec3};
use ferron_light::{
    Air, AirKind, Bands, Effort, Eye, Live, Look, Matter, Mesh, Moment, Sight, SightKind, Stage,
    Way, World,
};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let file = std::env::args()
        .nth(1)
        .ok_or("where should the picture go?")?;
    // A game has its own device, and hands it over with `GpuContext::from_wgpu`.
    let gpu = GpuContext::new_headless(false)?;

    // The world, in metres.
    let mut world = World::new();
    let wood = Matter::glossy(Bands::of_srgb([150, 100, 62]), 0.35);
    world.add(
        Mesh::block(Vec3::new(6.0, 0.1, 6.0), 1.0),
        wood,
        Affine3A::from_translation(Vec3::new(0.0, -0.05, 0.0)),
    )?;
    let bulb = Mesh::ball(0.05, 24);
    let light = Matter::lamp(Bands::of_heat(2700.0), 800.0, bulb.area());
    world.add(
        bulb,
        light,
        Affine3A::from_translation(Vec3::new(0.6, 1.4, -0.4)),
    )?;
    let ball = world.add(Mesh::ball(0.15, 64), Matter::glass(), Affine3A::IDENTITY)?;
    let evening = Moment::sun_at(0.25, 5.4);
    world.set_sky(Air::new(AirKind::default()).sky(&evening, 0.0));

    // What draws it.
    let (light_size, screen) = ([960, 540], [1920, 1080]);
    let mut stage = Stage::new(&gpu, &mut world, Way::best(&gpu))?;
    let mut live = Live::new(&gpu, &stage, light_size, Effort::default())?;
    let mut denoiser = Denoiser::new(&gpu, light_size, screen)?;
    let mut sight = Sight::new(&gpu, SightKind::default(), FORMAT);
    // Instead of a window's.
    let canvas = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("canvas"),
        size: wgpu::Extent3d {
            width: screen[0],
            height: screen[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());

    let eye = Eye::towards(Vec3::new(0.0, 0.9, 2.0), Vec3::new(0.0, 0.2, 0.0));
    let mut exposure = 1.0 / 100.0;
    for picture in 0..120 {
        let x = picture as f32 * 0.003 - 0.36;
        world.move_thing(ball, Affine3A::from_translation(Vec3::new(x, 0.15, 0.0)));

        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        stage.update(&gpu, &mut encoder, &mut world)?;
        let jitter = halton(picture);
        live.encode(&gpu, &mut encoder, &stage, eye, jitter, exposure)?;
        denoiser.encode(
            &gpu,
            &mut encoder,
            &Frame {
                light: &view(live.light()),
                knows_noise: true,
                diffuse: &view(live.diffuse()),
                specular: &view(live.specular()),
                normal: &view(live.normal()),
                motion: &view(live.motion()),
                mirrored_motion: Some(&view(live.mirrored_motion())),
                jitter,
                exposure,
            },
        );
        let look = Look {
            light: denoiser.picture(),
            uncut: Some(live.light()),
            motion: Some(live.motion()),
            mirrored_motion: Some(live.mirrored_motion()),
            matte: Some(live.diffuse()),
            fov: eye.fov,
            dt: 1.0 / 60.0,
        };
        sight.encode(&gpu, &mut encoder, look, (&view(&canvas), screen));
        gpu.queue.submit(Some(encoder.finish()));
        if let Some(white) = sight.white(&gpu, true)? {
            exposure = 1.0 / white;
        }
    }
    let bytes = read_rgba8_texture(&gpu, &canvas, screen[0], screen[1])?;
    ferron_view::image::write_rgba8_png(Path::new(&file), screen[0], screen[1], &bytes)?;
    Ok(())
}
