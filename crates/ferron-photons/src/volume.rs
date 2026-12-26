//! Light in 3D: lamps, glass, mirrors, rough and matte surfaces, haze, and curved space, seen by
//! a camera.
//!
//! A [`Tracer`] gathers light on a film, pass by pass. A [`Pacer`] cuts the passes into pieces that
//! don't keep the graphics card busy for long. When things move, there is no time for many passes: a
//! [`LiveFilm`] makes a noisy picture of each moment, for a denoiser to clear up.
//!
//! ```
//! use ferron_gpu::GpuContext;
//! use ferron_photons::volume::presets::{clear, facing, matte};
//! use ferron_photons::volume::scene::{Colours, Eye, Lamp, Matter, Scene, Thing};
//! use ferron_photons::volume::shape::Shape;
//! use ferron_photons::volume::spectrum::Glass;
//! use ferron_photons::volume::{Pacer, Tracer};
//! use glam::{Quat, Vec3, vec3};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let thing = |shape, matter, place, turn| Thing { shape, matter, place, turn };
//! let lamp = Lamp { colours: Colours::Glow(5800.0), radiance: 60.0, spread: 90.0 };
//! let scene = Scene {
//!     things: vec![
//!         // A floor, a glass ball above it, and a small round lamp that shines down on it.
//!         thing(Shape::block(vec3(2.0, 0.1, 2.0)), matte([0.8; 3]), vec3(0.0, -0.1, 0.0), Quat::IDENTITY),
//!         thing(Shape::Ball(0.3), clear(Glass::Crown), vec3(0.0, 0.4, 0.0), Quat::IDENTITY),
//!         thing(Shape::Disc(0.1, 0.0), Matter::Lamp(lamp), vec3(0.4, 2.0, 0.0), facing(-Vec3::Y)),
//!     ],
//!     ..Scene::default()
//! };
//!
//! // `true` asks for the software driver. A program with a device of its own uses `from_wgpu`.
//! let gpu = GpuContext::new_headless(true)?;
//! let (width, height, paths) = (64, 36, 4096);
//! let mut tracer = Tracer::new(&gpu, width, height, paths)?;
//! tracer.set_scene(&scene)?;
//! tracer.set_eye(Eye::looking(vec3(0.0, 1.0, 2.5), vec3(0.0, 0.2, 0.0), 0.7));
//! let mut pacer = Pacer::new(&gpu, 10.0);
//! for _ in 0..8 {
//!     pacer.pass(&gpu, &mut tracer)?;
//! }
//! let film = tracer.read(&gpu)?;
//! println!("X, Y and Z in the middle: {:?}", film[(height / 2 * width + width / 2) as usize]);
//! # assert!(film.iter().any(|xyz| xyz[1] > 0.1));
//! # Ok(())
//! # }
//! ```

pub mod clock;
pub mod drops;
mod guides;
mod level;
mod live;
pub mod optics;
mod pacer;
pub mod presets;
pub mod ray;
mod rough;
pub mod scene;
pub mod shape;
mod slow;
pub mod spectrum;
pub mod tracer;
mod waves;

pub use guides::Guides;
pub use level::{Level, LevelBuffers, MOST_NODES};
pub use live::LiveFilm;
pub use pacer::Pacer;
pub use slow::SlowFilm;
pub use tracer::{Grids, Tracer};
