//! Shaders of the light show by themselves that they need no costly checks of `wgpu`: see `ferron_gpu::Doubts`.

use std::sync::{Mutex, PoisonError};

use ferron_gpu::GpuContext;
use ferron_light::glam::{Affine3A, Vec3};
use ferron_light::{
    Air, AirKind, Bands, Clouds, Effort, Eye, Haze, Live, Matter, Mesh, Moment, Reference, Sight,
    SightKind, Smoke, Stage, Way, World,
};

/// What `ferron-gpu` says about checks that stay.
static KEPT: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct Listener;

impl log::Log for Listener {
    fn enabled(&self, about: &log::Metadata<'_>) -> bool {
        about.target().starts_with("ferron_gpu")
    }

    fn log(&self, record: &log::Record<'_>) {
        let text = record.args().to_string();
        if self.enabled(record.metadata()) && text.contains("keeps a check") {
            KEPT.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(text);
        }
    }

    fn flush(&self) {}
}

fn kept() -> Vec<String> {
    std::mem::take(&mut KEPT.lock().unwrap_or_else(PoisonError::into_inner))
}

/// A world with something of everything that has shaders of its own: tall clouds, fog, a fire, glass, lamps and the Sun.
fn everything() -> World {
    let mut world = World::new();
    let mut put = |mesh, matter, at: Vec3| {
        world
            .add(mesh, matter, Affine3A::from_translation(at))
            .expect("the shapes are fine")
    };
    let grey = Matter::matte(Bands([0.5; 4]));
    put(Mesh::block(Vec3::new(8.0, 0.2, 8.0), 1.0), grey, -Vec3::Y);
    put(Mesh::ball(0.4, 16), Matter::glass(), Vec3::ZERO);
    let bulb = Mesh::ball(0.1, 8);
    let area = bulb.area();
    let lamp = Matter::lamp(Bands::of_heat(3000.0), 800.0, area);
    put(bulb, lamp, Vec3::new(-1.0, 1.0, 0.0));
    world.set_haze(Some(Haze::fog(40.0).up_to(5.0, 5.0)));
    let corner = Vec3::new(1.0, -0.8, -0.5);
    world.set_smoke(Some(Smoke {
        heat: vec![1500.0; 512],
        ..Smoke::new(Haze::soot(), corner, 0.1, [8; 3], vec![1.0; 512])
    }));
    let air = Air::new(AirKind {
        side: 33,
        heights: vec![0.0],
        ..AirKind::default()
    });
    let clouds = Clouds {
        tall: 600.0,
        ..Clouds::default()
    };
    world.set_sky(air.sky_with(&Moment::sun_at(0.6, 1.0), 0.0, Some(&clouds)));
    world
}

#[test]
fn no_shader_of_the_light_keeps_a_check() {
    log::set_logger(&Listener).expect("nobody else listens");
    log::set_max_level(log::LevelFilter::Debug);
    let gpu = GpuContext::new_headless_with_rays(true).expect("lavapipe can trace rays");
    // It does hear about others.
    gpu.shader("endless", "fn wait() { loop { if false { break; } } }");
    assert_eq!(kept().len(), 1);
    for way in [Way::Hardware, Way::Tree] {
        let mut world = everything();
        let stage = Stage::new(&gpu, &mut world, way).expect("the world is fine");
        let eye = Eye::towards(Vec3::new(0.0, 0.5, 3.0), Vec3::ZERO);
        let effort = Effort {
            photons: 1 << 12,
            cells: 1 << 13,
            ..Effort::default()
        };
        let size = [32, 20];
        Live::new(&gpu, &stage, size, effort).expect("it fits");
        Reference::new(&gpu, &stage, size, eye, 1).expect("it fits");
        assert_eq!(kept(), Vec::<String>::new(), "with {way:?}");
    }
    let format = wgpu::TextureFormat::Rgba8Unorm;
    Sight::new(&gpu, SightKind::default(), format);
    assert_eq!(kept(), Vec::<String>::new());
}
