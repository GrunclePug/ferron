//! Ferron CLI and unified interactive studio: general-relativistic Kerr black hole
//! tracer and real-time forward spectral photon / GRIN optics simulator.

mod studio;

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::{Args, Parser, Subcommand, ValueEnum};
use glam::DVec3;

use ferron_blackhole::gpu_tracer::{BlackHolePipeline, DebugView, FrameTelemetry, RenderSettings};
use ferron_blackhole::kerr::{
    Camera, KerrParams, MAX_CAMERA_RADIUS, MAX_SPIN, MIN_CAMERA_HORIZON_MARGIN, r_isco, r_plus,
};
use ferron_blackhole::oracle::{RayStatus, trace_oracle_pixel};
use ferron_gpu::GpuContext;
use ferron_particles::MAX_SPECIES;
use ferron_photons::frame::PhotonFrame;
use ferron_photons::gpu_sim::{PhotonPipeline, PhotonSettings, PhotonTelemetry};
use ferron_photons::scene::{PhotonMode, PhotonScene, PhotonSceneId};
use ferron_space::planets;
use ferron_space::solar::{
    BODY_EARTH, BODY_IO, BODY_JUPITER, BODY_MARS, BODY_MERCURY, BODY_MOON, BODY_NEPTUNE, BODY_SUN,
    BODY_URANUS, BODY_VENUS, SolarFocus, SolarScale, SolarSystem,
};
use ferron_space::volume::Date;

use ferron_view::image::write_rgba8_png;

use crate::studio::{
    AirSetup, BlackHoleView, BodySetup, CouplingSetup, FEWEST_PARTICLES, FieldSetup, GRAINS,
    GravitySetup, HOLE_SPEED, HOLES_APART, HoleSetup, LightSetup, LightingSetup, LiquidSetup,
    MAX_PARTICLES, MAX_STARS, MOST_PARTICLES, MaterialSetup, PARTICLE_RADIUS, ParticleSetup,
    PlasmaSetup, QuantumSetup, RadiationSetup, Setup, SkySetup, StarSetup, StudioConfig,
    build_elements, is_many, most_things, run_studio, run_studio_headless,
};

#[derive(Debug, Parser)]
#[command(
    name = "ferron",
    version,
    about = "Physics simulations in 2D and 3D: bodies, orbits, particles, light and black holes"
)]
struct Cli {
    /// Force software Vulkan adapter (lavapipe) instead of hardware GPU.
    #[arg(long, global = true)]
    software: bool,

    /// Clear pictures with ferron's own network, even where NVIDIA's DLSS is there. Only matters in
    /// a build with DLSS.
    #[arg(long, global = true)]
    no_dlss: bool,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum DebugViewArg {
    Beauty,
    Steps,
    Redshift,
    HitClass,
}

impl From<DebugViewArg> for DebugView {
    fn from(value: DebugViewArg) -> Self {
        match value {
            DebugViewArg::Beauty => Self::Beauty,
            DebugViewArg::Steps => Self::StepHeatmap,
            DebugViewArg::Redshift => Self::Redshift,
            DebugViewArg::HitClass => Self::HitClass,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PhotonSceneArg {
    Prism,
    Cardioid,
    Lens,
    SolarSystem,
    Sandbox,
    Luneburg,
    OpticalBh,
    Mirage,
    KerrBeam,
    KerrPulsar,
}

impl PhotonSceneArg {
    /// The sandbox scene, or `None` for the solar system.
    fn id(self) -> Option<PhotonSceneId> {
        Some(match self {
            Self::SolarSystem => return None,
            Self::Prism => PhotonSceneId::Prism,
            Self::Cardioid => PhotonSceneId::Cardioid,
            Self::Lens => PhotonSceneId::Lens,
            Self::Sandbox => PhotonSceneId::Sandbox,
            Self::Luneburg => PhotonSceneId::GrinLuneburg,
            Self::OpticalBh => PhotonSceneId::GrinBlackHole,
            Self::Mirage => PhotonSceneId::GrinMirage,
            Self::KerrBeam => PhotonSceneId::KerrBeam,
            Self::KerrPulsar => PhotonSceneId::KerrPulsar,
        })
    }

    /// Name of the scene in the studio's menu.
    fn slug(self) -> &'static str {
        self.id().map_or("solar-system", PhotonSceneId::name)
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PhotonModeArg {
    Accumulate,
    Pulse,
}

impl From<PhotonModeArg> for PhotonMode {
    fn from(value: PhotonModeArg) -> Self {
        match value {
            PhotonModeArg::Accumulate => Self::Accumulate,
            PhotonModeArg::Pulse => Self::Pulse,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SolarFocusArg {
    LunarEclipse,
    SolarEclipse,
    Saturn,
    IoTransit,
    Binary,
    BhLens,
    System,
    Inner,
    Sun,
    Mercury,
    Venus,
    Earth,
    Moon,
    Mars,
    Jupiter,
    Io,
    Uranus,
    Neptune,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SolarScaleArg {
    Real,
    #[value(alias = "cartoon")]
    Orrery,
}

impl From<SolarScaleArg> for SolarScale {
    fn from(value: SolarScaleArg) -> Self {
        match value {
            SolarScaleArg::Real => Self::Real1To1,
            SolarScaleArg::Orrery => Self::Orrery,
        }
    }
}

#[derive(Debug, Clone, Args)]
struct SceneArgs {
    /// Dimensionless Kerr spin a in [-0.998, +0.998] (0 = Schwarzschild).
    #[arg(long, default_value_t = 0.95, allow_hyphen_values = true)]
    spin: f64,

    /// Camera Boyer-Lindquist radius in units of M.
    #[arg(long, default_value_t = 32.0)]
    radius: f64,

    /// Camera polar inclination in degrees (0 = north pole face-on, 90 = equatorial edge-on).
    #[arg(long, default_value_t = 82.0)]
    inclination: f64,

    /// Camera azimuth in degrees.
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    azimuth: f64,

    /// Vertical field of view in degrees.
    #[arg(long, default_value_t = 45.0)]
    fov: f64,

    /// Accretion disk outer radius in units of M.
    #[arg(long, default_value_t = 16.0)]
    disk_outer: f64,

    /// Disable the equatorial accretion disk (pure shadow + lensed sky).
    #[arg(long)]
    no_disk: bool,

    /// Peak accretion disk blackbody temperature scale in Kelvin (visible-band parameter).
    #[arg(long, default_value_t = 5500.0)]
    temp: f32,

    /// Exposure multiplier.
    #[arg(long, default_value_t = 1.8)]
    exposure: f32,

    /// Near-field RK4 radial step factor eta_near (r <= 3.5M).
    #[arg(long, default_value_t = 0.008)]
    eta_near: f32,

    /// Far-field RK4 radial step factor eta_far (r >= 14M).
    #[arg(long, default_value_t = 0.075)]
    eta_far: f32,

    /// Maximum RK4 steps per ray.
    #[arg(long, default_value_t = 2048)]
    max_steps: u32,

    /// Output visualization mode.
    #[arg(long, value_enum, default_value_t = DebugViewArg::Beauty)]
    debug: DebugViewArg,
}

impl SceneArgs {
    fn to_parts(&self) -> Result<(Camera, KerrParams, RenderSettings)> {
        ensure!(
            self.spin.abs() <= MAX_SPIN,
            "spin {} out of supported range [-{MAX_SPIN}, +{MAX_SPIN}]",
            self.spin
        );
        let min_r = r_plus(self.spin) + MIN_CAMERA_HORIZON_MARGIN;
        ensure!(
            self.radius >= min_r && self.radius <= MAX_CAMERA_RADIUS,
            "camera radius {} out of supported range [{min_r:.3}, {MAX_CAMERA_RADIUS}]",
            self.radius
        );
        let params = KerrParams::new(self.spin, self.disk_outer, 1000.0);
        let camera = Camera {
            radius: self.radius,
            inclination: self.inclination.clamp(0.0, 180.0).to_radians(),
            azimuth: self.azimuth.to_radians(),
            vfov: self.fov.clamp(5.0, 140.0).to_radians(),
        };
        let settings = RenderSettings {
            eta_near: self.eta_near,
            eta_far: self.eta_far,
            max_steps: self.max_steps,
            disk_enabled: !self.no_disk,
            disk_peak_temp_k: self.temp,
            exposure: self.exposure,
            debug_view: self.debug.into(),
            ..RenderSettings::default()
        };
        Ok((camera, params, settings))
    }
}

#[derive(Debug, Clone, Args)]
struct PhotonArgs {
    /// Forward photon scene preset.
    #[arg(long, value_enum, default_value_t = PhotonSceneArg::Prism)]
    scene: PhotonSceneArg,

    /// Accumulation (long-exposure caustics) or live Pulse wavefront flight.
    #[arg(long, value_enum, default_value_t = PhotonModeArg::Accumulate)]
    mode: PhotonModeArg,

    /// Number of simultaneously simulated forward photon packets.
    #[arg(long, default_value_t = 1_000_000)]
    photons: u32,

    /// Simulation substeps per frame.
    #[arg(long, default_value_t = 4)]
    substeps: u32,

    /// Kerr spin a in [-0.998, +0.998] (for kerr-beam / kerr-pulsar).
    #[arg(long, default_value_t = 0.95, allow_hyphen_values = true)]
    spin: f32,

    /// Glass / GRIN dispersion scale multiplier (leave unset to keep preset default).
    #[arg(long)]
    dispersion: Option<f32>,

    /// GRIN field strength multiplier (for luneburg / optical-bh / mirage).
    #[arg(long, default_value_t = 1.0)]
    strength: f32,

    /// Exposure multiplier.
    #[arg(long, default_value_t = 1.0)]
    exposure: f32,

    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u32,

    /// Solar System camera focus or staged astronomical event (`--scene solar-system`).
    #[arg(long, value_enum)]
    solar_focus: Option<SolarFocusArg>,

    /// Solar System scale mode (`orrery` / `cartoon` = exaggerated overview, `real` = exact 1:1 NASA ratios).
    #[arg(long, value_enum, default_value_t = SolarScaleArg::Orrery)]
    solar_scale: SolarScaleArg,
}

impl PhotonArgs {
    /// The scene to open in the sandbox; the plain prism when `--scene solar-system` is given.
    fn photon_scene(&self) -> PhotonScene {
        let Some(id) = self.scene.id() else {
            return PhotonScene::preset(PhotonSceneId::Prism);
        };
        let mut scene = PhotonScene::preset(id);
        scene.spin = self.spin.clamp(-0.998, 0.998);
        scene.grin_strength = self.strength.clamp(0.1, 3.0);
        if let Some(d) = self.dispersion {
            scene.dispersion_scale = d.clamp(0.0, 4.0);
        }
        build_elements(&mut scene);
        scene
    }

    fn solar_system(&self) -> SolarSystem {
        let mut solar = SolarSystem::new();
        solar.set_scale(self.solar_scale.into());
        match self.solar_focus {
            None => {}
            Some(SolarFocusArg::LunarEclipse) => solar.stage_lunar_eclipse(),
            Some(SolarFocusArg::SolarEclipse) => solar.stage_solar_eclipse(),
            Some(SolarFocusArg::Saturn) => solar.stage_saturn_rings(),
            Some(SolarFocusArg::IoTransit) => solar.stage_jupiter_io_transit(),
            Some(SolarFocusArg::Binary) => solar.stage_binary_shadows(),
            Some(SolarFocusArg::BhLens) => solar.stage_black_hole_lensing(),
            Some(SolarFocusArg::System) => solar.set_focus(SolarFocus::System),
            Some(SolarFocusArg::Inner) => solar.set_focus(SolarFocus::Inner),
            Some(SolarFocusArg::Sun) => solar.set_focus(SolarFocus::Body(BODY_SUN)),
            Some(SolarFocusArg::Mercury) => solar.set_focus(SolarFocus::Body(BODY_MERCURY)),
            Some(SolarFocusArg::Venus) => solar.set_focus(SolarFocus::Body(BODY_VENUS)),
            Some(SolarFocusArg::Earth) => solar.set_focus(SolarFocus::Body(BODY_EARTH)),
            Some(SolarFocusArg::Moon) => solar.set_focus(SolarFocus::Body(BODY_MOON)),
            Some(SolarFocusArg::Mars) => solar.set_focus(SolarFocus::Body(BODY_MARS)),
            Some(SolarFocusArg::Jupiter) => solar.set_focus(SolarFocus::Body(BODY_JUPITER)),
            Some(SolarFocusArg::Io) => solar.set_focus(SolarFocus::Body(BODY_IO)),
            Some(SolarFocusArg::Uranus) => solar.set_focus(SolarFocus::Body(BODY_URANUS)),
            Some(SolarFocusArg::Neptune) => solar.set_focus(SolarFocus::Body(BODY_NEPTUNE)),
        }
        solar
    }

    fn settings(&self) -> PhotonSettings {
        PhotonSettings {
            num_photons: self.photons.max(256),
            substeps: self.substeps.max(1),
            mode: self.mode.into(),
            exposure: self.exposure,
            seed: self.seed,
            ..PhotonSettings::default()
        }
    }

    /// The picture to draw without the studio, for an output of `width` x `height` pixels.
    fn frame(&self, width: u32, height: u32) -> PhotonFrame {
        if self.scene.id().is_some() {
            return self.photon_scene().frame();
        }
        let aspect = f64::from(width.max(1)) / f64::from(height.max(1));
        self.solar_system().frame(aspect).light
    }
}

/// A photon pipeline that can draw every scene, planets included.
fn photon_pipeline(
    gpu: &GpuContext,
    width: u32,
    height: u32,
    settings: &PhotonSettings,
) -> Result<PhotonPipeline> {
    Ok(PhotonPipeline::new(
        gpu,
        width,
        height,
        settings.num_photons,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        Some(planets::images()),
    )?)
}

/// Offscreen Studio rendering in place of the window (`view` and `photons view`).
#[derive(Debug, Clone, Args)]
struct HeadlessArgs {
    /// Render the Studio offscreen instead of opening a window, writing `studio.png` and
    /// `studio-state.txt` into DIR.
    #[arg(long, value_name = "DIR")]
    headless: Option<PathBuf>,

    /// Number of Studio frames to step before capturing (with `--headless`).
    #[arg(long, default_value_t = 8, requires = "headless")]
    frames: u32,

    /// Play back the keys and pointer actions in FILE (with `--headless`).
    #[arg(long, value_name = "FILE", requires = "headless")]
    input: Option<PathBuf>,

    /// Hurry as in a window, and print how long frames take (with `--headless`).
    #[arg(long, requires = "headless")]
    times: bool,
}

#[derive(Debug, Subcommand)]
enum PhotonCommand {
    /// Launch the interactive real-time forward photon viewer.
    View {
        #[command(flatten)]
        args: PhotonArgs,
        /// Initial window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Initial window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[command(flatten)]
        headless: HeadlessArgs,
    },
    /// Step the forward photon simulation headlessly and write a PNG screenshot.
    Render {
        #[command(flatten)]
        args: PhotonArgs,
        /// Output image width in pixels.
        #[arg(long, default_value_t = 1920)]
        width: u32,
        /// Output image height in pixels.
        #[arg(long, default_value_t = 1080)]
        height: u32,
        /// Number of frames to step before capturing.
        #[arg(long, default_value_t = 120)]
        frames: u32,
        /// Output PNG file path.
        #[arg(short, long, default_value = "photons.png")]
        output: PathBuf,
    },
    /// Benchmark forward photon simulation throughput on the active GPU.
    Bench {
        #[command(flatten)]
        args: PhotonArgs,
        /// Output image width in pixels.
        #[arg(long, default_value_t = 1920)]
        width: u32,
        /// Output image height in pixels.
        #[arg(long, default_value_t = 1080)]
        height: u32,
        /// Number of timed iterations.
        #[arg(long, default_value_t = 25)]
        iters: usize,
    },
}

/// What particles do, and whether they do it on a plane or in space.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum ParticleScene {
    #[value(name = "life-2d")]
    Life2d,
    #[value(name = "life-3d")]
    Life3d,
    #[value(name = "flock-2d")]
    Flock2d,
    #[value(name = "flock-3d")]
    Flock3d,
    #[value(name = "vicsek-2d")]
    Vicsek2d,
    #[value(name = "vicsek-3d")]
    Vicsek3d,
    #[value(name = "lenia-2d")]
    Lenia2d,
    #[value(name = "lenia-3d")]
    Lenia3d,
    #[value(name = "jelly-2d")]
    Jelly2d,
    #[value(name = "jelly-3d")]
    Jelly3d,
    #[value(name = "cloth-2d")]
    Cloth2d,
    #[value(name = "cloth-3d")]
    Cloth3d,
}

impl ParticleScene {
    fn slug(self) -> &'static str {
        match self {
            Self::Life2d => "life-2d",
            Self::Life3d => "life-3d",
            Self::Flock2d => "flock-2d",
            Self::Flock3d => "flock-3d",
            Self::Vicsek2d => "vicsek-2d",
            Self::Vicsek3d => "vicsek-3d",
            Self::Lenia2d => "lenia-2d",
            Self::Lenia3d => "lenia-3d",
            Self::Jelly2d => "jelly-2d",
            Self::Jelly3d => "jelly-3d",
            Self::Cloth2d => "cloth-2d",
            Self::Cloth3d => "cloth-3d",
        }
    }
}

fn particle_radius(text: &str) -> Result<f32, String> {
    let radius: f32 = text.parse().map_err(|_| "not a number".to_owned())?;
    let [smallest, largest] = PARTICLE_RADIUS;
    if (smallest..=largest).contains(&radius) {
        Ok(radius)
    } else {
        Err(format!("not between {smallest} and {largest}"))
    }
}

#[derive(Debug, Subcommand)]
enum ParticleCommand {
    /// Open the studio on one of the particle scenes. Each has its own defaults.
    View {
        #[arg(long, value_enum, default_value = "life-2d")]
        scene: ParticleScene,
        /// How many particles to start with.
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..=i64::from(MAX_PARTICLES)))]
        count: Option<u32>,
        /// How many species there are. The Vicsek model and Particle Lenia only have one. For
        /// jelly and cloth, how many things.
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..=i64::from(MAX_SPECIES)))]
        species: Option<u32>,
        /// How far particles notice each other, in a box of 1.6 x 1 or 1 x 1 x 1, from 0.001 to
        /// 0.3, or less if there are many. Without it, more particles get a shorter one. Jelly and
        /// cloth don't use it.
        #[arg(long, value_parser = particle_radius)]
        radius: Option<f32>,
        /// Chooses where the particles start, and what else is random.
        #[arg(long)]
        seed: Option<u32>,
        /// Initial window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Initial window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[command(flatten)]
        headless: HeadlessArgs,
    },
}

/// What bodies do, and whether they do it on a plane or in space.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum BodyScene {
    #[value(name = "pyramid-2d")]
    Pyramid2d,
    #[value(name = "pyramid-3d")]
    Pyramid3d,
    #[value(name = "pile-2d")]
    Pile2d,
    #[value(name = "pile-3d")]
    Pile3d,
    #[value(name = "bridge-2d")]
    Bridge2d,
    #[value(name = "bridge-3d")]
    Bridge3d,
    #[value(name = "soft-2d")]
    Soft2d,
    #[value(name = "soft-3d")]
    Soft3d,
    #[value(name = "cradle-2d")]
    Cradle2d,
    #[value(name = "pendulums-2d")]
    Pendulums2d,
    #[value(name = "wrecking-3d")]
    Wrecking3d,
    #[value(name = "ragdolls-3d")]
    Ragdolls3d,
    #[value(name = "spin-3d")]
    Spin3d,
}

impl BodyScene {
    fn slug(self) -> &'static str {
        match self {
            Self::Pyramid2d => "pyramid-2d",
            Self::Pyramid3d => "pyramid-3d",
            Self::Pile2d => "pile-2d",
            Self::Pile3d => "pile-3d",
            Self::Bridge2d => "bridge-2d",
            Self::Bridge3d => "bridge-3d",
            Self::Soft2d => "soft-2d",
            Self::Soft3d => "soft-3d",
            Self::Cradle2d => "cradle-2d",
            Self::Pendulums2d => "pendulums-2d",
            Self::Wrecking3d => "wrecking-3d",
            Self::Ragdolls3d => "ragdolls-3d",
            Self::Spin3d => "spin-3d",
        }
    }
}

#[derive(Debug, Subcommand)]
enum BodyCommand {
    /// Open the studio on one of the scenes with bodies. Each has its own defaults.
    View {
        #[arg(long, value_enum, default_value = "pyramid-2d")]
        scene: BodyScene,
        /// How many things to start with, up to the most that the scene can have.
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..=i64::from(most_things())))]
        count: Option<u32>,
        /// Chooses where things start, and what else is random.
        #[arg(long)]
        seed: Option<u32>,
        /// Move things with the GPU, which takes many more of them. Only for pyramids and piles.
        #[arg(long)]
        gpu: bool,
        /// Initial window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Initial window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[command(flatten)]
        headless: HeadlessArgs,
    },
}

/// What bodies do that attract each other.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum GravityScene {
    ThreeBodies,
    Pythagorean,
    Relativity,
    Planets,
    PassingStar,
    TiltedTriple,
    Trojans,
    Galaxy,
    Collision,
    Cartwheel,
    CosmicWeb,
    Cluster,
    FlatCollapse,
}

impl GravityScene {
    fn slug(self) -> &'static str {
        match self {
            Self::ThreeBodies => "three-bodies",
            Self::Pythagorean => "pythagorean",
            Self::Relativity => "relativity",
            Self::Planets => "planets",
            Self::PassingStar => "passing-star",
            Self::TiltedTriple => "tilted-triple",
            Self::Trojans => "trojans",
            Self::Galaxy => "galaxy",
            Self::Collision => "collision",
            Self::Cartwheel => "cartwheel",
            Self::CosmicWeb => "cosmic-web",
            Self::Cluster => "cluster",
            Self::FlatCollapse => "flat-collapse",
        }
    }
}

#[derive(Debug, Subcommand)]
enum GravityCommand {
    /// Open the studio on one of the scenes with orbits or very many stars. Each has its own
    /// defaults.
    View {
        #[arg(long, value_enum, default_value = "three-bodies")]
        scene: GravityScene,
        /// How many stars there are, from the galaxy on.
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..=i64::from(MAX_STARS)))]
        count: Option<u32>,
        /// Chooses what is random at the start, if anything is.
        #[arg(long)]
        seed: Option<u32>,
        /// Simulated time in a second, in the units of the scene: days for the planets, years for
        /// the passing star, Jupiter's years for the trojans, and millions of years for most
        /// scenes with many stars.
        #[arg(long)]
        speed: Option<f64>,
        /// Initial window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Initial window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[command(flatten)]
        headless: HeadlessArgs,
    },
}

/// What there is to see of black holes.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum HoleScene {
    Disk,
    Stars,
    Fall,
    M87,
    SgrA,
    Flare,
    Jet,
    Merger,
}

impl HoleScene {
    fn slug(self) -> &'static str {
        match self {
            Self::Disk => "hole-disk",
            Self::Stars => "hole-stars",
            Self::Fall => "hole-fall",
            Self::M87 => "hole-m87",
            Self::SgrA => "hole-sgr-a",
            Self::Flare => "hole-flare",
            Self::Jet => "hole-jet",
            Self::Merger => "hole-merger",
        }
    }
}

#[derive(Debug, Subcommand)]
enum HoleCommand {
    /// Open the studio on one of the scenes with black holes. Each has its own defaults.
    View {
        #[arg(long, value_enum, default_value = "disk")]
        scene: HoleScene,
        /// Chooses the faint stars, and the clouds in the gas.
        #[arg(long)]
        seed: Option<u32>,
        /// Spin of the hole, or of both, from -0.998 to 0.998. Two holes take up to 0.95.
        #[arg(long, allow_hyphen_values = true)]
        spin: Option<f64>,
        /// Simulated time in a second, in units of the mass, from 0.02 to 400: 1 is 21 s for Sgr A*.
        #[arg(long)]
        speed: Option<f64>,
        /// When to start, in the same units.
        #[arg(long)]
        at: Option<f64>,
        /// Mass of the lighter one of two holes over that of the heavier one, from 0.1 to 1.
        #[arg(long)]
        ratio: Option<f64>,
        /// How far apart two holes start, from 6 to 30 times their mass.
        #[arg(long)]
        apart: Option<f64>,
        /// Initial window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Initial window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[command(flatten)]
        headless: HeadlessArgs,
    },
}

/// What single photons, waves of matter, and atoms do.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum QuantumScene {
    OnePhoton,
    DelayedChoice,
    Eraser,
    PhotonsMeet,
    Bell,
    Bomb,
    ThreePhotons,
    Teleport,
    Sampler,
    YourTable,
    #[value(name = "photon-slits-2d")]
    PhotonSlits2d,
    #[value(name = "photon-slits-3d")]
    PhotonSlits3d,
    #[value(name = "photon-grating-2d")]
    PhotonGrating2d,
    #[value(name = "photon-lens-2d")]
    PhotonLens2d,
    #[value(name = "photon-spot-3d")]
    PhotonSpot3d,
    #[value(name = "tunnel-2d")]
    Tunnel2d,
    #[value(name = "bowl-2d")]
    Bowl2d,
    #[value(name = "bowl-3d")]
    Bowl3d,
    #[value(name = "hydrogen-3d")]
    Hydrogen3d,
    #[value(name = "electrons-2d")]
    Electrons2d,
    #[value(name = "bragg-2d")]
    Bragg2d,
    #[value(name = "coil-2d")]
    Coil2d,
    #[value(name = "corral-3d")]
    Corral3d,
    Swing,
    Revival,
    Cat,
    Squeezed,
    #[value(name = "fluorescence-3d")]
    Fluorescence3d,
    #[value(name = "two-atoms")]
    TwoAtoms,
}

impl QuantumScene {
    fn slug(self) -> &'static str {
        match self {
            Self::OnePhoton => "one-photon",
            Self::DelayedChoice => "delayed-choice",
            Self::Eraser => "eraser",
            Self::PhotonsMeet => "photons-meet",
            Self::Bell => "bell",
            Self::Bomb => "bomb",
            Self::ThreePhotons => "three-photons",
            Self::Teleport => "teleport",
            Self::Sampler => "sampler",
            Self::YourTable => "your-table",
            Self::PhotonSlits2d => "photon-slits-2d",
            Self::PhotonSlits3d => "photon-slits-3d",
            Self::PhotonGrating2d => "photon-grating-2d",
            Self::PhotonLens2d => "photon-lens-2d",
            Self::PhotonSpot3d => "photon-spot-3d",
            Self::Tunnel2d => "tunnel-2d",
            Self::Bowl2d => "bowl-2d",
            Self::Bowl3d => "bowl-3d",
            Self::Hydrogen3d => "hydrogen-3d",
            Self::Electrons2d => "electrons-2d",
            Self::Bragg2d => "bragg-2d",
            Self::Coil2d => "coil-2d",
            Self::Corral3d => "corral-3d",
            Self::Swing => "swing",
            Self::Revival => "revival",
            Self::Cat => "cat",
            Self::Squeezed => "squeezed",
            Self::Fluorescence3d => "fluorescence-3d",
            Self::TwoAtoms => "two-atoms",
        }
    }
}

#[derive(Debug, Subcommand)]
enum QuantumCommand {
    /// Open the studio on one of the scenes with single photons, waves of matter, or atoms. Each has
    /// its own defaults.
    View {
        #[arg(long, value_enum, default_value = "one-photon")]
        scene: QuantumScene,
        /// Chooses all clicks and jumps. The same seed gives the same ones.
        #[arg(long)]
        seed: Option<u32>,
        /// Cells along the longest side of a wave. Each scene has its own limits.
        #[arg(long)]
        cells: Option<u32>,
        /// How many times as fast as normal time passes.
        #[arg(long)]
        speed: Option<f32>,
        /// How much time has passed when it opens, in seconds at normal speed.
        #[arg(long)]
        ahead: Option<f32>,
        /// Initial window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Initial window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[command(flatten)]
        headless: HeadlessArgs,
    },
}

/// What fast particles do.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum RadiationScene {
    Tank,
    Ice,
    Crystal,
    Shower,
    Pool,
    #[value(name = "x-ray")]
    Xray,
    Luggage,
    Scanner,
    Pet,
    Neutrons,
    #[value(name = "chamber-2d")]
    Chamber2d,
    #[value(name = "tank-2d")]
    Tank2d,
    #[value(name = "scanner-2d")]
    Scanner2d,
    #[value(name = "pet-2d")]
    Pet2d,
    #[value(name = "neutrons-2d")]
    Neutrons2d,
}

impl RadiationScene {
    fn slug(self) -> &'static str {
        match self {
            Self::Tank => "tank",
            Self::Ice => "ice",
            Self::Crystal => "crystal",
            Self::Shower => "shower",
            Self::Pool => "pool",
            Self::Xray => "x-ray",
            Self::Luggage => "luggage",
            Self::Scanner => "scanner",
            Self::Pet => "pet",
            Self::Neutrons => "neutrons",
            Self::Chamber2d => "chamber-2d",
            Self::Tank2d => "tank-2d",
            Self::Scanner2d => "scanner-2d",
            Self::Pet2d => "pet-2d",
            Self::Neutrons2d => "neutrons-2d",
        }
    }
}

/// What decays in a PET scanner.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum PetTracer {
    /// F-18
    Fluorine,
    /// C-11
    Carbon,
    /// O-15
    Oxygen,
    /// Ga-68
    Gallium,
}

impl From<PetTracer> for ferron_radiation::Tracer {
    fn from(tracer: PetTracer) -> Self {
        match tracer {
            PetTracer::Fluorine => Self::FLUORINE,
            PetTracer::Carbon => Self::CARBON,
            PetTracer::Oxygen => Self::OXYGEN,
            PetTracer::Gallium => Self::GALLIUM,
        }
    }
}

/// What flies.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum FastParticle {
    Gamma,
    Electron,
    Positron,
    Muon,
    Antimuon,
    Pion,
    Antipion,
    Proton,
}

impl From<FastParticle> for ferron_radiation::Kind {
    fn from(particle: FastParticle) -> Self {
        match particle {
            FastParticle::Gamma => Self::Photon,
            FastParticle::Electron => Self::Electron,
            FastParticle::Positron => Self::Positron,
            FastParticle::Muon => Self::Muon,
            FastParticle::Antimuon => Self::AntiMuon,
            FastParticle::Pion => Self::Pion,
            FastParticle::Antipion => Self::AntiPion,
            FastParticle::Proton => Self::Proton,
        }
    }
}

#[derive(Debug, Subcommand)]
enum RadiationCommand {
    /// Open the studio on one of the scenes with fast particles, X-rays and their detectors. Each has
    /// its own defaults.
    View {
        #[arg(long, value_enum, default_value = "tank")]
        scene: RadiationScene,
        /// Chooses all that is random.
        #[arg(long)]
        seed: Option<u32>,
        /// What flies, where that can be chosen.
        #[arg(long, value_enum)]
        particle: Option<FastParticle>,
        /// Energy of its motion in MeV, up to 10 for neutrons, or the voltage of an X-ray tube in kV.
        #[arg(long)]
        energy: Option<f64>,
        /// Time that a scene shows in a second, in nanoseconds. For neutrons, how many times it grows
        /// tenfold.
        #[arg(long)]
        speed: Option<f64>,
        /// How long a CT scanner takes to go around, in seconds.
        #[arg(long)]
        turn: Option<f64>,
        /// How many cells a scan has from top to bottom.
        #[arg(long, value_parser = clap::value_parser!(u32).range(32..=640))]
        cells: Option<u32>,
        /// What decays in a PET scanner.
        #[arg(long, value_enum)]
        tracer: Option<PetTracer>,
        /// How many seconds of a PET scan pass in one.
        #[arg(long)]
        quick: Option<f64>,
        /// Boron in the water around neutrons, in millionths of its mass.
        #[arg(long)]
        boron: Option<f64>,
        /// Initial window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Initial window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[command(flatten)]
        headless: HeadlessArgs,
    },
}

/// What magnetised gas does.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum PlasmaScene {
    #[value(name = "vortices-2d")]
    Vortices2d,
    #[value(name = "rotor-2d")]
    Rotor2d,
    #[value(name = "blast-2d")]
    Blast2d,
    #[value(name = "blast-3d")]
    Blast3d,
    #[value(name = "fast-jet-2d")]
    FastJet2d,
    #[value(name = "fast-jet-3d")]
    FastJet3d,
    #[value(name = "islands-2d")]
    Islands2d,
    #[value(name = "arch-3d")]
    Arch3d,
    #[value(name = "shear-2d")]
    Shear2d,
    #[value(name = "ring-2d")]
    Ring2d,
    #[value(name = "ring-3d")]
    Ring3d,
    #[value(name = "spokes-2d")]
    Spokes2d,
    #[value(name = "jets-2d")]
    Jets2d,
    #[value(name = "strong-ring-3d")]
    StrongRing3d,
    #[value(name = "gas-telescope-3d")]
    GasTelescope3d,
}

impl PlasmaScene {
    fn slug(self) -> &'static str {
        match self {
            Self::Vortices2d => "vortices-2d",
            Self::Rotor2d => "rotor-2d",
            Self::Blast2d => "blast-2d",
            Self::Blast3d => "blast-3d",
            Self::FastJet2d => "fast-jet-2d",
            Self::FastJet3d => "fast-jet-3d",
            Self::Islands2d => "islands-2d",
            Self::Arch3d => "arch-3d",
            Self::Shear2d => "shear-2d",
            Self::Ring2d => "ring-2d",
            Self::Ring3d => "ring-3d",
            Self::Spokes2d => "spokes-2d",
            Self::Jets2d => "jets-2d",
            Self::StrongRing3d => "strong-ring-3d",
            Self::GasTelescope3d => "gas-telescope-3d",
        }
    }
}

#[derive(Debug, Subcommand)]
enum PlasmaCommand {
    /// Open the studio on one of the scenes with magnetised gas, in boxes or around a black hole.
    /// Each has its own defaults.
    View {
        #[arg(long, value_enum, default_value = "vortices-2d")]
        scene: PlasmaScene,
        /// Chooses what is uneven at the start. The same seed gives the same start.
        #[arg(long)]
        seed: Option<u32>,
        /// Cells along the longest side, or along the radius around a hole. Each scene has its own
        /// limits.
        #[arg(long)]
        cells: Option<u32>,
        /// How the hole turns, from -0.95 to 0.97.
        #[arg(long, allow_negative_numbers = true)]
        spin: Option<f32>,
        /// How strong the field is, as the slider of the scene has it.
        #[arg(long)]
        field: Option<f32>,
        /// How many times as fast as normal time passes.
        #[arg(long)]
        speed: Option<f32>,
        /// How much time has passed when it opens, in the units that the scene shows.
        #[arg(long)]
        ahead: Option<f32>,
        /// Initial window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Initial window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[command(flatten)]
        headless: HeadlessArgs,
    },
}

/// What waves and heat do.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum FieldScene {
    #[value(name = "slits-2d")]
    Slits2d,
    #[value(name = "lens-2d")]
    Lens2d,
    #[value(name = "film-2d")]
    Film2d,
    #[value(name = "crystal-2d")]
    Crystal2d,
    #[value(name = "disc-2d")]
    Disc2d,
    #[value(name = "array-2d")]
    Array2d,
    #[value(name = "radar-2d")]
    Radar2d,
    #[value(name = "antenna-3d")]
    Antenna3d,
    #[value(name = "horn-3d")]
    Horn3d,
    #[value(name = "flat-2d")]
    Flat2d,
    #[value(name = "dishes-2d")]
    Dishes2d,
    #[value(name = "room-3d")]
    Room3d,
    #[value(name = "cooler-2d")]
    Cooler2d,
    #[value(name = "cooler-3d")]
    Cooler3d,
    #[value(name = "flood-2d")]
    Flood2d,
    #[value(name = "beach-2d")]
    Beach2d,
    #[value(name = "group-2d")]
    Group2d,
    #[value(name = "tsunami-3d")]
    Tsunami3d,
    #[value(name = "pond-3d")]
    Pond3d,
    #[value(name = "boat-3d")]
    Boat3d,
    #[value(name = "doubler-2d")]
    Doubler2d,
    #[value(name = "mixing-2d")]
    Mixing2d,
    #[value(name = "soliton-2d")]
    Soliton2d,
    #[value(name = "laser-2d")]
    Laser2d,
    #[value(name = "microdisc-2d")]
    Microdisc2d,
    #[value(name = "powder-2d")]
    Powder2d,
    #[value(name = "gap-2d")]
    Gap2d,
    #[value(name = "pulses-2d")]
    Pulses2d,
    #[value(name = "timemirror-2d")]
    Timemirror2d,
    #[value(name = "timeslits-2d")]
    Timeslits2d,
    #[value(name = "timecrystal-2d")]
    Timecrystal2d,
    #[value(name = "grating-2d")]
    Grating2d,
    #[value(name = "stir-2d")]
    Stir2d,
    #[value(name = "leapfrog-2d")]
    Leapfrog2d,
    #[value(name = "snake-2d")]
    Snake2d,
    #[value(name = "horizon-2d")]
    Horizon2d,
    #[value(name = "tank-3d")]
    Tank3d,
    #[value(name = "filament-3d")]
    Filament3d,
    #[value(name = "braid-3d")]
    Braid3d,
    #[value(name = "cloak-2d")]
    Cloak2d,
    #[value(name = "backwards-2d")]
    Backwards2d,
    #[value(name = "split-3d")]
    Split3d,
    #[value(name = "tweezers-2d")]
    Tweezers2d,
}

impl FieldScene {
    fn slug(self) -> &'static str {
        match self {
            Self::Slits2d => "slits-2d",
            Self::Lens2d => "lens-2d",
            Self::Film2d => "film-2d",
            Self::Crystal2d => "crystal-2d",
            Self::Disc2d => "disc-2d",
            Self::Array2d => "array-2d",
            Self::Radar2d => "radar-2d",
            Self::Antenna3d => "antenna-3d",
            Self::Horn3d => "horn-3d",
            Self::Flat2d => "flat-2d",
            Self::Dishes2d => "dishes-2d",
            Self::Room3d => "room-3d",
            Self::Cooler2d => "cooler-2d",
            Self::Cooler3d => "cooler-3d",
            Self::Flood2d => "flood-2d",
            Self::Beach2d => "beach-2d",
            Self::Group2d => "group-2d",
            Self::Tsunami3d => "tsunami-3d",
            Self::Pond3d => "pond-3d",
            Self::Boat3d => "boat-3d",
            Self::Doubler2d => "doubler-2d",
            Self::Mixing2d => "mixing-2d",
            Self::Soliton2d => "soliton-2d",
            Self::Laser2d => "laser-2d",
            Self::Microdisc2d => "microdisc-2d",
            Self::Powder2d => "powder-2d",
            Self::Gap2d => "gap-2d",
            Self::Pulses2d => "pulses-2d",
            Self::Timemirror2d => "timemirror-2d",
            Self::Timeslits2d => "timeslits-2d",
            Self::Timecrystal2d => "timecrystal-2d",
            Self::Grating2d => "grating-2d",
            Self::Stir2d => "stir-2d",
            Self::Leapfrog2d => "leapfrog-2d",
            Self::Snake2d => "snake-2d",
            Self::Horizon2d => "horizon-2d",
            Self::Tank3d => "tank-3d",
            Self::Filament3d => "filament-3d",
            Self::Braid3d => "braid-3d",
            Self::Cloak2d => "cloak-2d",
            Self::Backwards2d => "backwards-2d",
            Self::Split3d => "split-3d",
            Self::Tweezers2d => "tweezers-2d",
        }
    }
}

#[derive(Debug, Subcommand)]
enum FieldCommand {
    /// Open the studio on one of the scenes with fields. Each has its own defaults.
    View {
        #[arg(long, value_enum, default_value = "slits-2d")]
        scene: FieldScene,
        /// Chooses what is random, such as where drops fall.
        #[arg(long)]
        seed: Option<u32>,
        /// Cells along the longest side. Each scene has its own limits.
        #[arg(long)]
        cells: Option<u32>,
        /// How many times as fast as normal.
        #[arg(long)]
        speed: Option<f32>,
        /// Start as if it had already run for this many seconds at normal speed.
        #[arg(long)]
        ahead: Option<f32>,
        /// Initial window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Initial window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[command(flatten)]
        headless: HeadlessArgs,
    },
}

/// Air that flows, and what it carries.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum AirScene {
    WindTunnel,
    VortexStreet,
    Wing,
    Cavity,
    #[value(name = "wind-3d")]
    Wind3d,
    WingTips,
    Waves,
    Convection,
    #[value(name = "smoke-2d")]
    Smoke2d,
    #[value(name = "fire-2d")]
    Fire2d,
    Rings,
    #[value(name = "smoke-3d")]
    Smoke3d,
    Campfire,
    #[value(name = "convection-3d")]
    Convection3d,
}

impl AirScene {
    fn slug(self) -> &'static str {
        match self {
            Self::WindTunnel => "wind-tunnel",
            Self::VortexStreet => "vortex-street",
            Self::Wing => "wing",
            Self::Cavity => "cavity",
            Self::Wind3d => "wind-3d",
            Self::WingTips => "wing-tips",
            Self::Waves => "waves",
            Self::Convection => "convection",
            Self::Smoke2d => "smoke-2d",
            Self::Fire2d => "fire-2d",
            Self::Rings => "rings",
            Self::Smoke3d => "smoke-3d",
            Self::Campfire => "campfire",
            Self::Convection3d => "convection-3d",
        }
    }
}

#[derive(Debug, Subcommand)]
enum AirCommand {
    /// Open the studio on one of the scenes with air. Each has its own defaults.
    View {
        #[arg(long, value_enum, default_value = "wind-tunnel")]
        scene: AirScene,
        /// Cells along the longest side of the box. More of them show finer eddies and take longer.
        #[arg(long, value_parser = clap::value_parser!(u32).range(32..=2048))]
        cells: Option<u32>,
        /// Chooses what is random at the start.
        #[arg(long)]
        seed: Option<u32>,
        /// Simulated time in a second: seconds for smoke and fire, and for the others the time in
        /// which the air gets as far as the thing in it is long.
        #[arg(long)]
        speed: Option<f32>,
        /// Draw smoke and fire in 3D the quick way, without following light through them.
        #[arg(long)]
        quick: bool,
        /// Show followed light as it comes, without ray reconstruction.
        #[arg(long, conflicts_with = "quick")]
        raw: bool,
        /// Initial window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Initial window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[command(flatten)]
        headless: HeadlessArgs,
    },
}

/// What pushes what in the studio.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum CouplingScene {
    #[value(name = "float-2d")]
    Float2d,
    #[value(name = "float-3d")]
    Float3d,
    #[value(name = "barge-2d")]
    Barge2d,
    #[value(name = "barge-3d")]
    Barge3d,
    #[value(name = "flag-2d")]
    Flag2d,
    #[value(name = "flag-3d")]
    Flag3d,
    #[value(name = "cards-2d")]
    Cards2d,
    #[value(name = "cards-3d")]
    Cards3d,
    #[value(name = "buggy-2d")]
    Buggy2d,
    #[value(name = "buggy-3d")]
    Buggy3d,
    Firelight,
}

impl CouplingScene {
    fn slug(self) -> &'static str {
        match self {
            Self::Float2d => "float-2d",
            Self::Float3d => "float-3d",
            Self::Barge2d => "barge-2d",
            Self::Barge3d => "barge-3d",
            Self::Flag2d => "flag-2d",
            Self::Flag3d => "flag-3d",
            Self::Cards2d => "cards-2d",
            Self::Cards3d => "cards-3d",
            Self::Buggy2d => "buggy-2d",
            Self::Buggy3d => "buggy-3d",
            Self::Firelight => "firelight",
        }
    }
}

#[derive(Debug, Subcommand)]
enum CouplingCommand {
    /// Open the studio on one of the scenes where kinds of physics meet. Each has its own defaults.
    View {
        #[arg(long, value_enum, default_value = "barge-3d")]
        scene: CouplingScene,
        /// How fine it is: particles of water, grains of sand, or cells along the flag, across the
        /// air or up the fire.
        #[arg(long, value_parser = clap::value_parser!(u32).range(12..=500_000))]
        detail: Option<u32>,
        /// Simulated seconds in a second.
        #[arg(long)]
        speed: Option<f32>,
        /// For the fire: show light as it comes, without ray reconstruction.
        #[arg(long)]
        raw: bool,
        /// Initial window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Initial window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[command(flatten)]
        headless: HeadlessArgs,
    },
}

/// What liquids do in the studio.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum LiquidScene {
    #[value(name = "dam-2d")]
    Dam2d,
    #[value(name = "dam-3d")]
    Dam3d,
    #[value(name = "drop-2d")]
    Drop2d,
    #[value(name = "drop-3d")]
    Drop3d,
    #[value(name = "tap-2d")]
    Tap2d,
    #[value(name = "fountain-3d")]
    Fountain3d,
    #[value(name = "honey-2d")]
    Honey2d,
    #[value(name = "honey-3d")]
    Honey3d,
    #[value(name = "oil-2d")]
    Oil2d,
    #[value(name = "oil-3d")]
    Oil3d,
    #[value(name = "waves-2d")]
    Waves2d,
    #[value(name = "waves-3d")]
    Waves3d,
    #[value(name = "shake-2d")]
    Shake2d,
    #[value(name = "shake-3d")]
    Shake3d,
    #[value(name = "wetting-2d")]
    Wetting2d,
    #[value(name = "drops-3d")]
    Drops3d,
}

impl LiquidScene {
    fn slug(self) -> &'static str {
        match self {
            Self::Dam2d => "dam-2d",
            Self::Dam3d => "dam-3d",
            Self::Drop2d => "drop-2d",
            Self::Drop3d => "drop-3d",
            Self::Tap2d => "tap-2d",
            Self::Fountain3d => "fountain-3d",
            Self::Honey2d => "honey-2d",
            Self::Honey3d => "honey-3d",
            Self::Oil2d => "oil-2d",
            Self::Oil3d => "oil-3d",
            Self::Waves2d => "waves-2d",
            Self::Waves3d => "waves-3d",
            Self::Shake2d => "shake-2d",
            Self::Shake3d => "shake-3d",
            Self::Wetting2d => "wetting-2d",
            Self::Drops3d => "drops-3d",
        }
    }
}

#[derive(Debug, Subcommand)]
enum LiquidCommand {
    /// Open the studio on one of the scenes with liquids. Each has its own defaults.
    View {
        #[arg(long, value_enum, default_value = "dam-2d")]
        scene: LiquidScene,
        /// How many particles the liquid is made of.
        #[arg(long, value_parser = clap::value_parser!(u32)
            .range(i64::from(FEWEST_PARTICLES)..=i64::from(MOST_PARTICLES)))]
        count: Option<u32>,
        /// Every number makes the liquid splash in another way.
        #[arg(long)]
        seed: Option<u32>,
        /// How thick the first liquid is, in pascal seconds: 0.001 for water, 10 for honey.
        #[arg(long)]
        viscosity: Option<f32>,
        /// Draw liquids in 3D the quick way, without following light through them.
        #[arg(long)]
        quick: bool,
        /// Show followed light as it comes, without ray reconstruction.
        #[arg(long, conflicts_with = "quick")]
        raw: bool,
        /// Initial window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Initial window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[command(flatten)]
        headless: HeadlessArgs,
    },
}

/// Sand, snow, mud, jelly or water, in 2D or in 3D.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum MaterialScene {
    #[value(name = "column-2d")]
    Column2d,
    #[value(name = "column-3d")]
    Column3d,
    #[value(name = "hourglass-2d")]
    Hourglass2d,
    #[value(name = "hourglass-3d")]
    Hourglass3d,
    #[value(name = "snowball-2d")]
    Snowball2d,
    #[value(name = "snowball-3d")]
    Snowball3d,
    #[value(name = "roller-2d")]
    Roller2d,
    #[value(name = "roller-3d")]
    Roller3d,
    #[value(name = "sandpit-2d")]
    Sandpit2d,
    #[value(name = "sandpit-3d")]
    Sandpit3d,
    #[value(name = "mud-2d")]
    Mud2d,
    #[value(name = "mud-3d")]
    Mud3d,
    #[value(name = "stretch-2d")]
    Stretch2d,
    #[value(name = "stretch-3d")]
    Stretch3d,
    #[value(name = "bucket-2d")]
    Bucket2d,
    #[value(name = "bucket-3d")]
    Bucket3d,
}

impl MaterialScene {
    fn slug(self) -> &'static str {
        match self {
            Self::Column2d => "column-2d",
            Self::Column3d => "column-3d",
            Self::Hourglass2d => "hourglass-2d",
            Self::Hourglass3d => "hourglass-3d",
            Self::Snowball2d => "snowball-2d",
            Self::Snowball3d => "snowball-3d",
            Self::Roller2d => "roller-2d",
            Self::Roller3d => "roller-3d",
            Self::Sandpit2d => "sandpit-2d",
            Self::Sandpit3d => "sandpit-3d",
            Self::Mud2d => "mud-2d",
            Self::Mud3d => "mud-3d",
            Self::Stretch2d => "stretch-2d",
            Self::Stretch3d => "stretch-3d",
            Self::Bucket2d => "bucket-2d",
            Self::Bucket3d => "bucket-3d",
        }
    }
}

#[derive(Debug, Subcommand)]
enum MaterialCommand {
    /// Open the studio on one of the scenes with materials. Each has its own defaults.
    View {
        #[arg(long, value_enum, default_value = "column-3d")]
        scene: MaterialScene,
        /// About how many grains there are. More of them show smaller things, and take shorter
        /// steps.
        #[arg(
            long,
            value_parser = clap::value_parser!(u32).range(i64::from(GRAINS[0])..=i64::from(GRAINS[1]))
        )]
        count: Option<u32>,
        /// Chooses how irregular the grains are at the start.
        #[arg(long)]
        seed: Option<u32>,
        /// Simulated seconds in a second.
        #[arg(long)]
        speed: Option<f32>,
        /// Draw matter in 3D the quick way, without following light through the scene.
        #[arg(long)]
        quick: bool,
        /// Show followed light as it comes, without ray reconstruction.
        #[arg(long, conflicts_with = "quick")]
        raw: bool,
        /// Initial window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Initial window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[command(flatten)]
        headless: HeadlessArgs,
    },
}

/// Light in 3D.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum LightScene {
    Prism,
    Balls,
    Wine,
    Diamond,
    Rainbow,
    Pool,
    Disco,
    Telescope,
    Ring,
    Room,
    Metals,
    Bottle,
    Race,
    Sheets,
    Pond,
    Bubble,
    Oil,
    Newton,
    Beetle,
    Lenses,
    Stress,
    Ruler,
    Calcite,
    Cross,
    Discs,
    Fog,
    Corona,
    Halo,
    Night,
    Laser,
}

impl LightScene {
    fn slug(self) -> &'static str {
        match self {
            Self::Prism => "light-prism",
            Self::Balls => "light-balls",
            Self::Wine => "light-wine",
            Self::Diamond => "light-diamond",
            Self::Rainbow => "light-rainbow",
            Self::Pool => "light-pool",
            Self::Disco => "light-disco",
            Self::Telescope => "light-telescope",
            Self::Ring => "light-ring",
            Self::Room => "light-room",
            Self::Metals => "light-metals",
            Self::Bottle => "light-bottle",
            Self::Race => "light-race",
            Self::Sheets => "light-sheets",
            Self::Pond => "light-pond",
            Self::Bubble => "light-bubble",
            Self::Oil => "light-oil",
            Self::Newton => "light-newton",
            Self::Beetle => "light-beetle",
            Self::Lenses => "light-lenses",
            Self::Stress => "light-stress",
            Self::Ruler => "light-ruler",
            Self::Calcite => "light-calcite",
            Self::Cross => "light-cross",
            Self::Discs => "light-discs",
            Self::Fog => "light-fog",
            Self::Corona => "light-corona",
            Self::Halo => "light-halo",
            Self::Night => "light-night",
            Self::Laser => "light-laser",
        }
    }
}

#[derive(Debug, Subcommand)]
enum LightCommand {
    /// Open the studio on one of the scenes with light in 3D.
    View {
        #[arg(long, value_enum, default_value = "prism")]
        scene: LightScene,
        /// Start of the random numbers.
        #[arg(long)]
        seed: Option<u32>,
        /// Follow light from the eye only. This is slower, and what the other way is checked
        /// against.
        #[arg(long)]
        plain: bool,
        /// Show light as it comes, without ray reconstruction.
        #[arg(long)]
        raw: bool,
        /// Most straight pieces from a lamp to the eye. Each scene has its own default.
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..=250))]
        bounces: Option<u32>,
        /// Stop in slow motion so many nanoseconds after the lamps flash. Light goes 30 cm in each.
        #[arg(long, value_name = "NANOSECONDS")]
        moment: Option<f64>,
        /// Initial window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Initial window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,
        /// Without a window, each frame follows light for one more pass.
        #[command(flatten)]
        headless: HeadlessArgs,
    },
}

/// Places lit by photons, to walk through.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum LightingScene {
    House,
    Church,
    Street,
    Room,
    File,
}

impl LightingScene {
    fn slug(self) -> &'static str {
        match self {
            Self::House => "lighting-house",
            Self::Church => "lighting-church",
            Self::Street => "lighting-street",
            Self::Room => "lighting-room",
            Self::File => "lighting-file",
        }
    }
}

#[derive(Debug, Subcommand)]
enum LightingCommand {
    /// Open the studio in one of the places.
    View {
        /// With a file, the place in it.
        #[arg(long, value_enum)]
        scene: Option<LightingScene>,
        /// A glTF file (.gltf or .glb) to walk through.
        #[arg(long)]
        file: Option<PathBuf>,
        /// Hour of the day, from 0 to 24.
        #[arg(long)]
        hour: Option<f32>,
        /// The part of the sky with clouds, from 0 to 1.
        #[arg(long)]
        clouds: Option<f32>,
        /// Fill the air with fog in which one can see so many metres.
        #[arg(long, value_name = "METRES")]
        fog: Option<f32>,
        /// Light a camp fire where one looks at the start.
        #[arg(long)]
        fire: bool,
        /// Where to stand at the start, such as "kitchen". The panel lists the names.
        #[arg(long)]
        view: Option<String>,
        /// Show light as it comes, without ray reconstruction.
        #[arg(long)]
        raw: bool,
        /// Follow every photon from the eye, without cells. This is slower, and what the light
        /// of a game is checked against.
        #[arg(long)]
        exact: bool,
        /// Initial window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Initial window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[command(flatten)]
        headless: HeadlessArgs,
    },
}

/// The solar system in 3D.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum SkyScene {
    System,
    Earthrise,
    Shadow,
    Totality,
    Redmoon,
    Ring,
    Crescent,
    Transit,
    Jupiter,
    Saturn,
}

impl SkyScene {
    fn slug(self) -> &'static str {
        match self {
            Self::System => "space3d-system",
            Self::Earthrise => "space3d-earthrise",
            Self::Shadow => "space3d-shadow",
            Self::Totality => "space3d-totality",
            Self::Redmoon => "space3d-redmoon",
            Self::Ring => "space3d-ring",
            Self::Crescent => "space3d-crescent",
            Self::Transit => "space3d-transit",
            Self::Jupiter => "space3d-jupiter",
            Self::Saturn => "space3d-saturn",
        }
    }
}

#[derive(Debug, Subcommand)]
enum SpaceCommand {
    /// Open the studio on one of the scenes with the solar system in 3D.
    View {
        #[arg(long, value_enum, default_value = "system")]
        scene: SkyScene,
        /// When, in Universal Time, such as 2026-08-12T17:46, from 1900 to 2099. Each scene has
        /// its own date.
        #[arg(long)]
        date: Option<Date>,
        /// Stand on the Earth, at a latitude and a longitude in degrees: north and east are
        /// positive.
        #[arg(long, num_args = 2, value_names = ["LATITUDE", "LONGITUDE"], allow_negative_numbers = true)]
        place: Option<Vec<f64>>,
        /// Start of the random numbers.
        #[arg(long)]
        seed: Option<u32>,
        /// Initial window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Initial window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,
        /// Without a window, each frame adds one sample to every pixel.
        #[command(flatten)]
        headless: HeadlessArgs,
    },
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Launch the interactive windowed Kerr black hole orbit viewer.
    View {
        #[command(flatten)]
        scene: SceneArgs,
        /// Initial window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Initial window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[command(flatten)]
        headless: HeadlessArgs,
    },
    /// Render a single deterministic Kerr black hole frame headlessly to PNG.
    Render {
        #[command(flatten)]
        scene: SceneArgs,
        /// Output image width in pixels.
        #[arg(long, default_value_t = 1920)]
        width: u32,
        /// Output image height in pixels.
        #[arg(long, default_value_t = 1080)]
        height: u32,
        /// Output PNG file path.
        #[arg(short, long, default_value = "render.png")]
        output: PathBuf,
    },
    /// Run the headless Kerr black hole GPU benchmark gate across 720p, 1440p, and 4K.
    Bench {
        #[command(flatten)]
        scene: SceneArgs,
        /// Number of timed iterations per resolution.
        #[arg(long, default_value_t = 9)]
        iters: usize,
    },
    /// Run cross-formulation Kerr GPU vs CPU f64 oracle accuracy verification across views.
    Verify {
        /// Grid width (default 512 for hardware GPU gate, use 64 for fast lavapipe check).
        #[arg(long, default_value_t = 512)]
        width: u32,
        /// Grid height.
        #[arg(long, default_value_t = 512)]
        height: u32,
        /// Near-field RK4 radial step factor eta_near.
        #[arg(long, default_value_t = 0.008)]
        eta_near: f32,
        /// Far-field RK4 radial step factor eta_far.
        #[arg(long, default_value_t = 0.075)]
        eta_far: f32,
        /// Maximum RK4 steps per ray.
        #[arg(long, default_value_t = 2048)]
        max_steps: u32,
    },
    /// Rigid and soft bodies that fall, collide and swing, in 2D and 3D.
    Bodies {
        #[command(subcommand)]
        command: BodyCommand,
    },
    /// Boats, flags, falling cards, wheels in sand and firelight: things that push each other.
    Coupling {
        #[command(subcommand)]
        command: CouplingCommand,
    },
    /// Liquids: water, oil and honey in tanks, from taps and as drops.
    Liquids {
        #[command(subcommand)]
        command: LiquidCommand,
    },
    /// Wind around things, smoke, fire and warm air, in 2D and 3D.
    Air {
        #[command(subcommand)]
        command: AirCommand,
    },
    /// Black holes: glowing gas, bent stars, the way in, what radio telescopes see, and two that
    /// merge.
    Blackhole {
        #[command(subcommand)]
        command: HoleCommand,
    },
    /// Orbits of planets and stars, colliding galaxies, and how the universe got its shape.
    Gravity {
        #[command(subcommand)]
        command: GravityCommand,
    },
    /// Fast particles and the light they make, X-rays, and what detects them.
    Radiation {
        #[command(subcommand)]
        command: RadiationCommand,
    },
    /// Fields on grids: light, sound, heat and water waves.
    Fields {
        #[command(subcommand)]
        command: FieldCommand,
    },
    /// Single photons, waves of matter, and atoms with light, with exact chances.
    Quantum {
        #[command(subcommand)]
        command: QuantumCommand,
    },
    /// Magnetised gas in 2D and 3D: slow, as fast as light, and around a black hole
    Plasma {
        #[command(subcommand)]
        command: PlasmaCommand,
    },
    /// Sand, snow, mud, jelly and water, in 2D and 3D.
    Materials {
        #[command(subcommand)]
        command: MaterialCommand,
    },
    /// Lamps, glass and mirrors in 3D, with every colour and all reflections.
    Light {
        #[command(subcommand)]
        command: LightCommand,
    },
    /// Places to walk through, lit by photons while everything moves.
    Lighting {
        #[command(subcommand)]
        command: LightingCommand,
    },
    /// The solar system in 3D at its true scale, on any date from 1900 to 2099.
    Space {
        #[command(subcommand)]
        command: SpaceCommand,
    },
    /// Particles that attract, repel and follow each other, in 2D and 3D.
    Particles {
        #[command(subcommand)]
        command: ParticleCommand,
    },
    /// Forward spectral photon simulator (dispersive optics & relativistic Kerr wavefronts).
    Photons {
        #[command(subcommand)]
        command: PhotonCommand,
    },
}

fn print_telemetry(label: &str, t: &FrameTelemetry) {
    let total = u64::from(t.width) * u64::from(t.height);
    let exh_pct = if total > 0 {
        (t.budget_exhausted_count as f64) * 100.0 / (total as f64)
    } else {
        0.0
    };
    let p1 = t
        .pass1_trace_ms
        .map(|v| format!("{v:.2} ms"))
        .unwrap_or_else(|| "n/a".into());
    let p2 = t
        .pass2_shade_ms
        .map(|v| format!("{v:.2} ms"))
        .unwrap_or_else(|| "n/a".into());
    let p3 = t
        .pass3_post_ms
        .map(|v| format!("{v:.2} ms"))
        .unwrap_or_else(|| "n/a".into());
    println!(
        "{label} ({}x{}): Pass1={p1}, Pass2={p2}, Pass3={p3}, wall={:.2} ms, {:.1} Mrays/s | steps mean={:.1} p95={} max={} SIMT={:.1}% | hit={} cap={} sky={} exh={} ({exh_pct:.3}%)",
        t.width,
        t.height,
        t.wall_ms,
        t.rays_per_sec * 1e-6,
        t.mean_steps,
        t.p95_steps,
        t.max_steps_seen,
        t.simt_efficiency * 100.0,
        t.disk_hit_count,
        t.captured_count,
        t.escaped_count,
        t.budget_exhausted_count,
    );
}

fn print_photon_telemetry(label: &str, t: &PhotonTelemetry) {
    let p1 = t
        .pass1_step_ms
        .map(|v| format!("{v:.2} ms"))
        .unwrap_or_else(|| "n/a".into());
    let p2 = t
        .pass2_resolve_ms
        .map(|v| format!("{v:.2} ms"))
        .unwrap_or_else(|| "n/a".into());
    let p3 = t
        .pass3_agx_ms
        .map(|v| format!("{v:.2} ms"))
        .unwrap_or_else(|| "n/a".into());
    match t.mode {
        PhotonMode::Accumulate => println!(
            "{label} ({}x{}, {:.1}K full paths/f): Step={p1}, Resolve={p2}, AgX={p3}, wall={:.2} ms, {:.2} M full paths/s | frames={}",
            t.width,
            t.height,
            f64::from(t.dispatched_photons) * 1e-3,
            t.wall_ms,
            t.photon_throughput_per_sec * 1e-6,
            t.accum_frames,
        ),
        PhotonMode::Pulse => println!(
            "{label} ({}x{}, {:.2}M photons x{} substeps): Step={p1}, Resolve={p2}, AgX={p3}, wall={:.2} ms, {:.2} B photon-steps/s | frames={}",
            t.width,
            t.height,
            f64::from(t.dispatched_photons) * 1e-6,
            t.substeps,
            t.wall_ms,
            t.photon_throughput_per_sec * 1e-9,
            t.accum_frames,
        ),
    }
}

fn angle_wrap(a: f64, b: f64) -> f64 {
    (a - b + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
}

#[expect(
    clippy::disallowed_methods,
    reason = "wall-clock timing printed by the verify report"
)]
fn run_verify_view(
    gpu: &GpuContext,
    label: &str,
    camera: Camera,
    params: KerrParams,
    settings: RenderSettings,
    width: u32,
    height: u32,
) -> Result<()> {
    let t0 = Instant::now();
    let mut pipeline =
        BlackHolePipeline::new(gpu, width, height, wgpu::TextureFormat::Rgba8UnormSrgb)?;
    let (gpu_hits, gpu_skies) = pipeline.trace_and_readback(gpu, &camera, &params, &settings)?;
    let aspect = f64::from(width) / f64::from(height);
    let w = width as usize;
    let h = height as usize;
    let total = w * h;

    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(h.max(1));
    let rows_per_chunk = h.div_ceil(threads);
    let mut cpu_results = Vec::with_capacity(total);
    let chunks: Vec<_> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let y0 = t * rows_per_chunk;
            let y1 = ((t + 1) * rows_per_chunk).min(h);
            if y0 >= y1 {
                continue;
            }
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity((y1 - y0) * w);
                for py in y0..y1 {
                    let ndc_y = 1.0 - ((py as f64 + 0.5) / (h as f64)) * 2.0;
                    for px in 0..w {
                        let ndc_x = ((px as f64 + 0.5) / (w as f64)) * 2.0 - 1.0;
                        local.push(trace_oracle_pixel(
                            &camera,
                            params,
                            ndc_x,
                            ndc_y,
                            aspect,
                            settings.disk_enabled,
                        ));
                    }
                }
                local
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("oracle worker panicked"))
            .collect()
    });
    for mut c in chunks {
        cpu_results.append(&mut c);
    }

    let r_in = r_isco(params.spin);
    let r_out = params.disk_outer;
    let mut mismatches = 0_usize;
    let mut budget_exhausted = 0_usize;
    let mut interior = 0_usize;
    let mut max_r_rel = 0.0_f64;
    let mut max_phi = 0.0_f64;
    let mut max_g_rel = 0.0_f64;
    let mut max_dir = 0.0_f64;

    for py in 0..h {
        for px in 0..w {
            let idx = py * w + px;
            let gh = gpu_hits[idx];
            let gs = gh.status();
            let cr = cpu_results[idx];
            if gs == RayStatus::BudgetExhausted {
                budget_exhausted += 1;
            }

            let mut near_boundary = cr.status == RayStatus::BudgetExhausted;
            if cr.status == RayStatus::DiskHit
                && ((cr.r_hit - r_in).abs() < 0.08 * r_in
                    || (r_out - cr.r_hit).abs() < 0.05 * r_out)
            {
                near_boundary = true;
            }
            if !near_boundary {
                let y0 = py.saturating_sub(2);
                let y1 = (py + 2).min(h - 1);
                let x0 = px.saturating_sub(2);
                let x1 = (px + 2).min(w - 1);
                'nb: for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        let nr = cpu_results[ny * w + nx];
                        if nr.status != cr.status || nr.order != cr.order {
                            near_boundary = true;
                            break 'nb;
                        }
                    }
                }
            }
            if near_boundary {
                continue;
            }
            interior += 1;
            if gs != cr.status {
                mismatches += 1;
                continue;
            }
            match cr.status {
                RayStatus::DiskHit => {
                    max_r_rel = max_r_rel.max((f64::from(gh.r_hit) - cr.r_hit).abs() / cr.r_hit);
                    max_phi = max_phi.max(angle_wrap(f64::from(gh.phi_hit), cr.phi_ks_cart).abs());
                    max_g_rel = max_g_rel.max(
                        (f64::from(gh.redshift_g) - cr.redshift_g).abs() / cr.redshift_g.max(1e-6),
                    );
                }
                RayStatus::Escaped => {
                    let gd = DVec3::new(
                        f64::from(gpu_skies[idx][0]),
                        f64::from(gpu_skies[idx][1]),
                        f64::from(gpu_skies[idx][2]),
                    )
                    .normalize();
                    max_dir = max_dir.max(libm::acos(gd.dot(cr.escape_dir_ks).clamp(-1.0, 1.0)));
                }
                RayStatus::Captured | RayStatus::BudgetExhausted => {}
            }
        }
    }

    let exh_pct = (budget_exhausted as f64) * 100.0 / (total as f64);
    println!(
        "[{label} {width}x{height} a={:+.3}] ({:.2}s) interior={interior}/{total} mismatches={mismatches} exh={budget_exhausted} ({exh_pct:.4}%) max_r_rel={max_r_rel:.2e} max_phi={max_phi:.2e} max_g_rel={max_g_rel:.2e} max_dir={max_dir:.2e}",
        params.spin,
        t0.elapsed().as_secs_f64()
    );

    ensure!(
        mismatches == 0,
        "[{label}] {mismatches} interior classification mismatches"
    );
    ensure!(
        exh_pct < 0.1,
        "[{label}] budget exhaustion {exh_pct:.4}% >= 0.1%"
    );
    ensure!(
        max_r_rel < 1e-3,
        "[{label}] max_r_rel {max_r_rel:.2e} >= 1e-3"
    );
    ensure!(max_phi < 2e-3, "[{label}] max_phi {max_phi:.2e} >= 2e-3");
    ensure!(
        max_g_rel < 1e-3,
        "[{label}] max_g_rel {max_g_rel:.2e} >= 1e-3"
    );
    ensure!(max_dir < 1e-3, "[{label}] max_dir {max_dir:.2e} >= 1e-3");
    Ok(())
}

/// Open the Studio window, or render it offscreen when `--headless` is given.
fn launch_studio(cfg: StudioConfig, headless: &HeadlessArgs) -> Result<()> {
    let Some(dir) = &headless.headless else {
        return run_studio(cfg);
    };
    let input = headless
        .input
        .as_ref()
        .map(|p| std::fs::read_to_string(p).with_context(|| format!("read {}", p.display())))
        .transpose()?;
    let out = run_studio_headless(cfg, headless.frames, input.as_deref(), headless.times, dir)?;
    println!("Saved {}", out.png.display());
    println!("Saved {}", out.state.display());
    Ok(())
}

fn main() -> Result<()> {
    env_logger::init();
    let cli = Cli::parse();

    let Some(command) = cli.command else {
        // Bare `ferron` opens the unified studio in Space -> Solar System (Orrery system view).
        return run_studio(StudioConfig {
            scene: None,
            setup: Setup::default(),
            width: 1440,
            height: 860,
            force_fallback: cli.software,
            dlss: !cli.no_dlss,
        });
    };

    match command {
        Command::View {
            scene,
            width,
            height,
            headless,
        } => {
            let (camera, params, settings) = scene.to_parts()?;
            launch_studio(
                StudioConfig {
                    scene: Some("blackhole-3d"),
                    setup: Setup {
                        black_hole: BlackHoleView {
                            camera,
                            params,
                            settings,
                        },
                        ..Setup::default()
                    },
                    width,
                    height,
                    force_fallback: cli.software,
                    dlss: !cli.no_dlss,
                },
                &headless,
            )
        }
        Command::Render {
            scene,
            width,
            height,
            output,
        } => {
            let (camera, params, settings) = scene.to_parts()?;
            let gpu = GpuContext::new_headless(cli.software)?;
            let mut pipeline =
                BlackHolePipeline::new(&gpu, width, height, wgpu::TextureFormat::Rgba8UnormSrgb)?;
            let (rgba, telemetry) =
                pipeline.render_headless(&gpu, &camera, &params, &settings, true)?;
            write_rgba8_png(&output, width, height, &rgba)
                .with_context(|| format!("write PNG to {}", output.display()))?;
            println!(
                "Adapter: {} ({:?})",
                gpu.adapter_info.name, gpu.adapter_info.device_type
            );
            print_telemetry("Render", &telemetry);
            println!("Saved {}", output.display());
            Ok(())
        }
        Command::Bench { scene, iters } => {
            let (camera, params, settings) = scene.to_parts()?;
            let gpu = GpuContext::new_headless(cli.software)?;
            println!(
                "Adapter: {} ({:?}), spin={:+.3}, r_obs={:.1}M, inc={:.1} deg, eta=({:.3}, {:.3})",
                gpu.adapter_info.name,
                gpu.adapter_info.device_type,
                params.spin,
                camera.radius,
                camera.inclination.to_degrees(),
                settings.eta_near,
                settings.eta_far
            );
            for (label, w, h) in [
                ("720p-drag", 1280, 720),
                ("1440p-full", 2560, 1440),
                ("4K-settle", 3840, 2160),
            ] {
                let mut pipeline =
                    BlackHolePipeline::new(&gpu, w, h, wgpu::TextureFormat::Rgba8UnormSrgb)?;
                let tel = pipeline.benchmark(&gpu, &camera, &params, &settings, 2, iters)?;
                print_telemetry(label, &tel);
            }
            Ok(())
        }
        Command::Verify {
            width,
            height,
            eta_near,
            eta_far,
            max_steps,
        } => {
            let gpu = GpuContext::new_headless(cli.software)?;
            println!(
                "Verifying on adapter: {} ({:?}) at {width}x{height}",
                gpu.adapter_info.name, gpu.adapter_info.device_type
            );
            let base_settings = RenderSettings {
                eta_near,
                eta_far,
                max_steps,
                ..RenderSettings::default()
            };
            run_verify_view(
                &gpu,
                "prograde-extremal",
                Camera {
                    radius: 25.0,
                    inclination: 82.0_f64.to_radians(),
                    azimuth: 0.0,
                    vfov: 45.0_f64.to_radians(),
                },
                KerrParams::new(0.998, 20.0, 1000.0),
                base_settings,
                width,
                height,
            )?;
            run_verify_view(
                &gpu,
                "retrograde-extremal",
                Camera {
                    radius: 25.0,
                    inclination: 82.0_f64.to_radians(),
                    azimuth: 0.0,
                    vfov: 45.0_f64.to_radians(),
                },
                KerrParams::new(-0.998, 20.0, 1000.0),
                base_settings,
                width,
                height,
            )?;
            run_verify_view(
                &gpu,
                "near-polar-kerr",
                Camera {
                    radius: 25.0,
                    inclination: 0.01,
                    azimuth: 0.4,
                    vfov: 45.0_f64.to_radians(),
                },
                KerrParams::new(0.9, 20.0, 1000.0),
                base_settings,
                width,
                height,
            )?;
            run_verify_view(
                &gpu,
                "edge-on-shadow",
                Camera {
                    radius: 25.0,
                    inclination: std::f64::consts::FRAC_PI_2,
                    azimuth: 0.0,
                    vfov: 45.0_f64.to_radians(),
                },
                KerrParams::new(0.998, 20.0, 1000.0),
                RenderSettings {
                    disk_enabled: false,
                    ..base_settings
                },
                width,
                height,
            )?;
            println!("ALL VERIFICATION GATES PASSED.");
            Ok(())
        }
        Command::Bodies { command } => {
            let BodyCommand::View {
                scene,
                count,
                seed,
                gpu,
                width,
                height,
                headless,
            } = command;
            let scene = Some(scene.slug());
            launch_studio(
                StudioConfig {
                    scene,
                    setup: Setup {
                        bodies: BodySetup {
                            scene,
                            count,
                            seed,
                            gpu,
                        },
                        ..Setup::default()
                    },
                    width,
                    height,
                    force_fallback: cli.software,
                    dlss: !cli.no_dlss,
                },
                &headless,
            )
        }
        Command::Air { command } => {
            let AirCommand::View {
                scene,
                cells,
                seed,
                speed,
                quick,
                raw,
                width,
                height,
                headless,
            } = command;
            ensure!(
                speed.is_none_or(|speed| speed.is_finite() && speed > 0.0),
                "--speed has to be above 0"
            );
            let scene = Some(scene.slug());
            launch_studio(
                StudioConfig {
                    scene,
                    setup: Setup {
                        air: AirSetup {
                            scene,
                            // A whole number of the blocks that the grid is halved into.
                            cells: cells.map(|cells| cells.next_multiple_of(16)),
                            seed,
                            speed,
                            quick,
                            raw,
                        },
                        ..Setup::default()
                    },
                    width,
                    height,
                    force_fallback: cli.software,
                    dlss: !cli.no_dlss,
                },
                &headless,
            )
        }
        Command::Blackhole { command } => {
            let HoleCommand::View {
                scene,
                seed,
                spin,
                speed,
                at,
                ratio,
                apart,
                width,
                height,
                headless,
            } = command;
            let within = |value: Option<f64>, range: std::ops::RangeInclusive<f64>| {
                value.is_none_or(|value| range.contains(&value))
            };
            let merger = matches!(scene, HoleScene::Merger);
            let most = if merger { 0.95 } else { 0.998 };
            anyhow::ensure!(
                within(spin, -most..=most),
                "--spin has to be from -{most} to {most}"
            );
            anyhow::ensure!(
                within(speed, HOLE_SPEED),
                "--speed has to be from {} to {}",
                HOLE_SPEED.start(),
                HOLE_SPEED.end()
            );
            anyhow::ensure!(
                at.is_none_or(|at| at.is_finite() && at >= 0.0),
                "--at has to be 0 or more"
            );
            anyhow::ensure!(
                merger || (ratio.is_none() && apart.is_none()),
                "--ratio and --apart are for two holes"
            );
            anyhow::ensure!(within(ratio, 0.1..=1.0), "--ratio has to be from 0.1 to 1");
            anyhow::ensure!(
                within(apart, HOLES_APART),
                "--apart has to be from {} to {}",
                HOLES_APART.start(),
                HOLES_APART.end()
            );
            let scene = Some(scene.slug());
            launch_studio(
                StudioConfig {
                    scene,
                    setup: Setup {
                        holes: HoleSetup {
                            scene,
                            seed,
                            spin,
                            speed,
                            at,
                            ratio,
                            apart,
                        },
                        ..Setup::default()
                    },
                    width,
                    height,
                    force_fallback: cli.software,
                    dlss: !cli.no_dlss,
                },
                &headless,
            )
        }
        Command::Gravity { command } => {
            let GravityCommand::View {
                scene,
                count,
                seed,
                speed,
                width,
                height,
                headless,
            } = command;
            anyhow::ensure!(
                speed.is_none_or(|speed| speed.is_finite() && speed > 0.0),
                "--speed has to be above 0"
            );
            anyhow::ensure!(
                count.is_none() || is_many(scene.slug()),
                "--count is for scenes with very many stars"
            );
            let scene = Some(scene.slug());
            launch_studio(
                StudioConfig {
                    scene,
                    setup: Setup {
                        gravity: GravitySetup { scene, seed, speed },
                        stars: StarSetup {
                            scene,
                            count,
                            seed,
                            speed: speed.map(|speed| speed as f32),
                        },
                        ..Setup::default()
                    },
                    width,
                    height,
                    force_fallback: cli.software,
                    dlss: !cli.no_dlss,
                },
                &headless,
            )
        }
        Command::Radiation { command } => {
            let RadiationCommand::View {
                scene,
                seed,
                particle,
                energy,
                speed,
                cells,
                turn,
                tracer,
                quick,
                boron,
                width,
                height,
                headless,
            } = command;
            anyhow::ensure!(
                [energy, speed, turn, quick]
                    .iter()
                    .flatten()
                    .all(|v| v.is_finite() && *v > 0.0),
                "--energy, --speed, --turn and --quick have to be above 0"
            );
            let other = !matches!(scene, RadiationScene::Neutrons | RadiationScene::Neutrons2d);
            anyhow::ensure!(
                other || energy.is_none_or(|energy| energy <= 10.0),
                "neutrons have up to 10 MeV"
            );
            anyhow::ensure!(
                boron.is_none_or(|boron| (0.0..=100_000.0).contains(&boron)),
                "--boron has to be from 0 to 100000"
            );
            let scene = Some(scene.slug());
            launch_studio(
                StudioConfig {
                    scene,
                    setup: Setup {
                        radiation: RadiationSetup {
                            scene,
                            seed,
                            particle: particle.map(Into::into),
                            energy,
                            speed,
                            cells,
                            turn,
                            tracer: tracer.map(Into::into),
                            quick,
                            boron,
                        },
                        ..Setup::default()
                    },
                    width,
                    height,
                    force_fallback: cli.software,
                    dlss: !cli.no_dlss,
                },
                &headless,
            )
        }
        Command::Fields { command } => {
            let FieldCommand::View {
                scene,
                seed,
                cells,
                speed,
                ahead,
                width,
                height,
                headless,
            } = command;
            anyhow::ensure!(
                speed.is_none_or(|speed| speed.is_finite() && speed > 0.0),
                "--speed has to be above 0"
            );
            anyhow::ensure!(
                ahead.is_none_or(|ahead| (0.0..=3600.0).contains(&ahead)),
                "--ahead has to be from 0 to 3600"
            );
            let scene = Some(scene.slug());
            launch_studio(
                StudioConfig {
                    scene,
                    setup: Setup {
                        fields: FieldSetup {
                            scene,
                            seed,
                            cells,
                            speed,
                            ahead,
                        },
                        ..Setup::default()
                    },
                    width,
                    height,
                    force_fallback: cli.software,
                    dlss: !cli.no_dlss,
                },
                &headless,
            )
        }
        Command::Quantum { command } => {
            let QuantumCommand::View {
                scene,
                seed,
                cells,
                speed,
                ahead,
                width,
                height,
                headless,
            } = command;
            anyhow::ensure!(
                speed.is_none_or(|speed| speed.is_finite() && speed > 0.0),
                "--speed has to be above 0"
            );
            anyhow::ensure!(
                ahead.is_none_or(|ahead| (0.0..=3600.0).contains(&ahead)),
                "--ahead has to be from 0 to 3600"
            );
            let scene = Some(scene.slug());
            launch_studio(
                StudioConfig {
                    scene,
                    setup: Setup {
                        quantum: QuantumSetup {
                            scene,
                            seed,
                            cells,
                            speed,
                            ahead,
                        },
                        ..Setup::default()
                    },
                    width,
                    height,
                    force_fallback: cli.software,
                    dlss: !cli.no_dlss,
                },
                &headless,
            )
        }
        Command::Plasma { command } => {
            let PlasmaCommand::View {
                scene,
                seed,
                cells,
                spin,
                field,
                speed,
                ahead,
                width,
                height,
                headless,
            } = command;
            anyhow::ensure!(
                speed.is_none_or(|speed| speed.is_finite() && speed > 0.0),
                "--speed has to be above 0"
            );
            anyhow::ensure!(
                ahead.is_none_or(|ahead| (0.0..=100_000.0).contains(&ahead)),
                "--ahead has to be from 0 to 100000"
            );
            anyhow::ensure!(
                [spin, field].into_iter().flatten().all(f32::is_finite),
                "--spin and --field have to be numbers"
            );
            let scene = Some(scene.slug());
            launch_studio(
                StudioConfig {
                    scene,
                    setup: Setup {
                        plasma: PlasmaSetup {
                            scene,
                            seed,
                            cells,
                            spin,
                            field,
                            speed,
                            ahead,
                        },
                        ..Setup::default()
                    },
                    width,
                    height,
                    force_fallback: cli.software,
                    dlss: !cli.no_dlss,
                },
                &headless,
            )
        }
        Command::Coupling { command } => {
            let CouplingCommand::View {
                scene,
                detail,
                speed,
                raw,
                width,
                height,
                headless,
            } = command;
            anyhow::ensure!(
                speed.is_none_or(|v| v.is_finite() && v > 0.0),
                "--speed must be above 0"
            );
            let scene = Some(scene.slug());
            launch_studio(
                StudioConfig {
                    scene,
                    setup: Setup {
                        coupling: CouplingSetup {
                            scene,
                            detail,
                            speed,
                            raw,
                        },
                        ..Setup::default()
                    },
                    width,
                    height,
                    force_fallback: cli.software,
                    dlss: !cli.no_dlss,
                },
                &headless,
            )
        }
        Command::Liquids { command } => {
            let LiquidCommand::View {
                scene,
                count,
                seed,
                viscosity,
                quick,
                raw,
                width,
                height,
                headless,
            } = command;
            anyhow::ensure!(
                viscosity.is_none_or(|v| v.is_finite() && v >= 0.0),
                "--viscosity can't be below 0"
            );
            let scene = Some(scene.slug());
            launch_studio(
                StudioConfig {
                    scene,
                    setup: Setup {
                        liquids: LiquidSetup {
                            scene,
                            count,
                            seed,
                            viscosity,
                            quick,
                            raw,
                        },
                        ..Setup::default()
                    },
                    width,
                    height,
                    force_fallback: cli.software,
                    dlss: !cli.no_dlss,
                },
                &headless,
            )
        }
        Command::Materials { command } => {
            let MaterialCommand::View {
                scene,
                count,
                seed,
                speed,
                quick,
                raw,
                width,
                height,
                headless,
            } = command;
            anyhow::ensure!(
                speed.is_none_or(|speed| speed.is_finite() && speed > 0.0),
                "--speed has to be above 0"
            );
            let scene = Some(scene.slug());
            launch_studio(
                StudioConfig {
                    scene,
                    setup: Setup {
                        materials: MaterialSetup {
                            scene,
                            count,
                            seed,
                            speed,
                            quick,
                            raw,
                        },
                        ..Setup::default()
                    },
                    width,
                    height,
                    force_fallback: cli.software,
                    dlss: !cli.no_dlss,
                },
                &headless,
            )
        }
        Command::Light { command } => {
            let LightCommand::View {
                scene,
                seed,
                plain,
                raw,
                bounces,
                moment,
                width,
                height,
                headless,
            } = command;
            ensure!(
                moment.is_none_or(f64::is_finite),
                "--moment needs a number of nanoseconds"
            );
            let scene = Some(scene.slug());
            launch_studio(
                StudioConfig {
                    scene,
                    setup: Setup {
                        light: LightSetup {
                            scene,
                            seed,
                            plain,
                            raw,
                            bounces,
                            moment: moment.map(|time| time * 1e-9),
                        },
                        ..Setup::default()
                    },
                    width,
                    height,
                    force_fallback: cli.software,
                    dlss: !cli.no_dlss,
                },
                &headless,
            )
        }
        Command::Lighting { command } => {
            let LightingCommand::View {
                scene,
                file,
                hour,
                clouds,
                fog,
                fire,
                view,
                raw,
                exact,
                width,
                height,
                headless,
            } = command;
            ensure!(
                hour.is_none_or(|hour| (0.0..=24.0).contains(&hour)),
                "--hour needs a number from 0 to 24"
            );
            ensure!(
                clouds.is_none_or(|part| (0.0..=1.0).contains(&part)),
                "--clouds needs a number from 0 to 1"
            );
            ensure!(
                fog.is_none_or(|sight| (1.0..=1e5).contains(&sight)),
                "--fog needs a number of metres from 1 to 100000"
            );
            let scene = scene.unwrap_or(match file {
                Some(_) => LightingScene::File,
                None => LightingScene::House,
            });
            ensure!(
                file.is_some() == matches!(scene, LightingScene::File),
                "--file and the scene \"file\" go together"
            );
            let scene = Some(scene.slug());
            launch_studio(
                StudioConfig {
                    scene,
                    setup: Setup {
                        lighting: LightingSetup {
                            scene,
                            file,
                            hour,
                            cover: clouds,
                            fog,
                            fire,
                            view,
                            raw,
                            exact,
                        },
                        ..Setup::default()
                    },
                    width,
                    height,
                    force_fallback: cli.software,
                    dlss: !cli.no_dlss,
                },
                &headless,
            )
        }
        Command::Space { command } => {
            let SpaceCommand::View {
                scene,
                date,
                place,
                seed,
                width,
                height,
                headless,
            } = command;
            let place = match place.as_deref() {
                Some(&[latitude, longitude]) => {
                    ensure!(latitude.abs() <= 90.0, "a latitude is between -90 and 90");
                    Some([latitude, longitude])
                }
                _ => None,
            };
            let scene = Some(scene.slug());
            launch_studio(
                StudioConfig {
                    scene,
                    setup: Setup {
                        sky: SkySetup {
                            scene,
                            seed,
                            date,
                            place,
                        },
                        ..Setup::default()
                    },
                    width,
                    height,
                    force_fallback: cli.software,
                    dlss: !cli.no_dlss,
                },
                &headless,
            )
        }
        Command::Particles { command } => {
            let ParticleCommand::View {
                scene,
                count,
                species,
                radius,
                seed,
                width,
                height,
                headless,
            } = command;
            let scene = Some(scene.slug());
            launch_studio(
                StudioConfig {
                    scene,
                    setup: Setup {
                        particles: ParticleSetup {
                            scene,
                            count,
                            species,
                            radius,
                            seed,
                        },
                        ..Setup::default()
                    },
                    width,
                    height,
                    force_fallback: cli.software,
                    dlss: !cli.no_dlss,
                },
                &headless,
            )
        }
        Command::Photons { command } => match command {
            PhotonCommand::View {
                args,
                width,
                height,
                headless,
            } => launch_studio(
                StudioConfig {
                    scene: Some(args.scene.slug()),
                    setup: Setup {
                        solar: args.solar_system(),
                        photon_scene: args.photon_scene(),
                        photon_settings: args.settings(),
                        ..Setup::default()
                    },
                    width,
                    height,
                    force_fallback: cli.software,
                    dlss: !cli.no_dlss,
                },
                &headless,
            ),
            PhotonCommand::Render {
                args,
                width,
                height,
                frames,
                output,
            } => {
                let settings = args.settings();
                let frame = args.frame(width, height);
                let gpu = GpuContext::new_headless(cli.software)?;
                let mut pipeline = photon_pipeline(&gpu, width, height, &settings)?;
                let (rgba, tel) = pipeline.render_headless(&gpu, &frame, &settings, frames)?;
                write_rgba8_png(&output, width, height, &rgba)
                    .with_context(|| format!("write PNG to {}", output.display()))?;
                println!(
                    "Adapter: {} ({:?})",
                    gpu.adapter_info.name, gpu.adapter_info.device_type
                );
                print_photon_telemetry(args.scene.slug(), &tel);
                println!("Saved {}", output.display());
                Ok(())
            }
            PhotonCommand::Bench {
                args,
                width,
                height,
                iters,
            } => {
                let settings = args.settings();
                let frame = args.frame(width, height);
                let gpu = GpuContext::new_headless(cli.software)?;
                println!(
                    "Adapter: {} ({:?}), scene={}, mode={:?}",
                    gpu.adapter_info.name,
                    gpu.adapter_info.device_type,
                    args.scene.slug(),
                    settings.mode
                );
                let mut pipeline = photon_pipeline(&gpu, width, height, &settings)?;
                let tel = pipeline.benchmark(&gpu, &frame, &settings, 5, iters)?;
                print_photon_telemetry(args.scene.slug(), &tel);
                Ok(())
            }
        },
    }
}
