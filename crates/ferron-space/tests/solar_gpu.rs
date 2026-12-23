//! The solar system drawn on lavapipe with its built-in pictures.

use ferron_gpu::GpuContext;
use ferron_photons::gpu_sim::{PhotonPipeline, PhotonSettings};
use ferron_space::planets;
use ferron_space::solar::SolarSystem;

const SIZE: (u32, u32) = (128, 72);

fn render(gpu: &GpuContext, system: &SolarSystem) -> Vec<u8> {
    let settings = PhotonSettings {
        num_photons: 16_384,
        seed: 1337,
        ..PhotonSettings::default()
    };
    let mut pipeline = PhotonPipeline::new(
        gpu,
        SIZE.0,
        SIZE.1,
        settings.num_photons,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        Some(planets::images()),
    )
    .expect("lavapipe meets the limits");
    let frame = system.frame(f64::from(SIZE.0) / f64::from(SIZE.1)).light;
    let (image, _) = pipeline
        .render_headless(gpu, &frame, &settings, 12)
        .expect("render the solar system");
    image
}

#[test]
fn solar_system_renders_the_same_twice() {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let system = SolarSystem::new();
    let image = render(&gpu, &system);
    let lit = image
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[..3].iter().any(|&c| c > 40))
        .count();
    assert!(lit > 100, "only {lit} lit pixels");
    assert!(image == render(&gpu, &system), "two runs differ");
}
