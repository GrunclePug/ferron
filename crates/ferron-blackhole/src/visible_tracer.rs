//! What an eye would see around a black hole: a disk that glows, the stars, and the Milky Way.
//!
//! Four passes: `visible.wgsl` follows one ray back for each pixel and gathers the light of the
//! disk, and looks again with more rays where the pixels next to it differ. `find_stars` in
//! `sky.wgsl` looks for the stars between the rays, and `compose` puts them together with the Milky
//! Way. The picture is light without an upper end, for a pass that maps it to a screen.
//!
//! Paths, colours and brightness of the disk are right for its temperature, its motion and the pull
//! of the hole. What is chosen for looks: how the disk is built, its clouds, and how bright it is
//! against the stars. A real one would outshine all of them.

use ferron_gpu::GpuContext;
use ferron_view::spectrum::{BLACKBODY_T_REF, integrate_blackbody_xyz};

use crate::canvas::{Canvas, ROWS_WARM, constants, run, uniform};
use crate::gas::{SoftDisk, hottest};
use crate::gas_tracer::GasError;
use crate::kerr::r_isco;
use crate::rays::Kerr;
use crate::refine::{First, Refine};
use crate::settings::{Eye, Uniforms};
use crate::sky::{SkyLook, Stars};

/// How long clouds in the disk last before others take their place.
const CLOUDS_LAST: f64 = 160.0;

/// What light is looked at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Colours {
    /// Red, green and blue as an eye sees them.
    Eye,
    /// One frequency in Hz, in grey.
    One(f64),
}

/// What to draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibleView {
    pub kerr: Kerr,
    /// From far away all of the sky behind the hole is in one direction, so stars need an eye that
    /// is near it.
    pub eye: Eye,
    pub disk: Option<SoftDisk>,
    /// A black body of this temperature in kelvin is drawn with a brightness of one.
    pub white: f64,
    pub sky: Option<SkyLook>,
    /// How fine steps are.
    pub fineness: f64,
}

/// Where the passes can write how long they take.
#[derive(Debug, Default)]
pub struct Writes<'a> {
    pub rays: Option<wgpu::ComputePassTimestampWrites<'a>>,
    pub refine: Option<wgpu::ComputePassTimestampWrites<'a>>,
    pub stars: Option<wgpu::ComputePassTimestampWrites<'a>>,
    pub compose: Option<wgpu::ComputePassTimestampWrites<'a>>,
}

/// Format of the picture.
pub const PICTURE: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Pictures of a black hole as an eye would see it.
pub struct VisibleTracer {
    /// Without a disk, with a smooth one, and with clouds. Each is made when it is needed.
    pipelines: [Option<(wgpu::ComputePipeline, Refine)>; 3],
    settings: wgpu::Buffer,
    canvas: Canvas,
    /// What the table for the disk was made for.
    warm: Option<(Kerr, SoftDisk)>,
}

impl VisibleTracer {
    /// What a device has to allow for pictures of this size.
    pub fn required_limits(width: u32, height: u32) -> wgpu::Limits {
        Canvas::required_limits(width, height)
    }

    /// Set up pictures of `size` pixels in front of these stars.
    pub fn new(
        gpu: &GpuContext,
        size: [u32; 2],
        stars: Stars,
        colours: Colours,
    ) -> Result<Self, GasError> {
        Ok(Self {
            pipelines: [None, None, None],
            settings: uniform(gpu, "visible-settings", size_of::<Uniforms>()),
            canvas: Canvas::new(gpu, size, stars, colours)?,
            warm: None,
        })
    }

    pub fn size(&self) -> [u32; 2] {
        self.canvas.size
    }

    /// Change the size of the picture. What is in it is lost.
    pub fn resize(&mut self, gpu: &GpuContext, size: [u32; 2]) -> Result<(), GasError> {
        self.canvas.resize(gpu, size)
    }

    /// The picture: linear light in the colours of Rec. 709, without an upper end.
    pub fn picture(&self) -> &wgpu::Texture {
        &self.canvas.picture
    }

    /// The light of the disk for each pixel as three `f32`, and how much gets through from behind.
    /// From a single ray in the middle of the pixel, without what more rays make of it.
    pub fn glow(&self) -> &wgpu::Buffer {
        &self.canvas.glow
    }

    /// For the ray of each pixel, the direction of the sky that it ends in, and the frequency there
    /// over that at the eye. All zero where it doesn't get there.
    pub fn ways(&self) -> &wgpu::Buffer {
        &self.canvas.ways
    }

    /// Record a picture into [`VisibleTracer::picture`].
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        view: &VisibleView,
        mut writes: Writes<'_>,
    ) {
        let kind = match &view.disk {
            None => 0,
            Some(disk) if disk.roughness == 0.0 => 1,
            Some(_) => 2,
        };
        self.write_settings(gpu, encoder, view);
        let (trace, refine) = &*self.pipelines[kind].get_or_insert_with(|| {
            let source = source(kind);
            let trace = gpu.compute_pipeline(&source, "visible");
            (trace, Refine::new(gpu, &source))
        });
        let canvas = &self.canvas;
        let group = gpu.bind_group(
            trace,
            &[
                (0, &self.settings),
                (1, &canvas.tables),
                (2, &canvas.glow),
                (3, &canvas.ways),
            ],
        );
        let (name, groups) = ("visible-rays", canvas.groups());
        run(encoder, name, trace, &[&group], writes.rays.take(), groups);
        // Without a disk there is nothing that is thinner than a pixel, but for the stars.
        if view.disk.is_some() {
            let first = First {
                settings: &self.settings,
                light: &canvas.glow,
                tables: &canvas.tables,
            };
            let writes = writes.refine.take();
            refine.encode(gpu, encoder, &first, &canvas.fine, |_| None, writes);
        }
        canvas.finish(gpu, encoder, view.disk.is_some(), view.sky, writes);
    }

    fn write_settings(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        view: &VisibleView,
    ) {
        let kerr = view.kerr;
        let reach = view.disk.map_or(20.0, |disk| 1.05 * disk.outer);
        let mut uniforms =
            Uniforms::seen_from(kerr, &view.eye, self.canvas.size, reach, view.fineness);
        // Stars show where a path ends more clearly than gas shows where it goes.
        uniforms.steps[0] *= 0.5;
        uniforms.steps[3] = (1.0 / brightness(view.white)) as f32;
        if let Some(disk) = view.disk {
            uniforms.gas[0] =
                [disk.height, disk.outer, disk.depth, disk.roughness].map(|part| part as f32);
            // Clouds are told apart by their number, so that times stay small.
            let clouds = view.eye.time() / CLOUDS_LAST;
            let number = clouds.floor();
            uniforms.gas[1] = [
                r_isco(kerr.spin),
                (clouds - number) * CLOUDS_LAST,
                number,
                CLOUDS_LAST,
            ]
            .map(|part| part as f32);
            let same = |old: &(Kerr, SoftDisk)| {
                old.0 == kerr && (old.1.kelvin, old.1.outer) == (disk.kelvin, disk.outer)
            };
            if !self.warm.as_ref().is_some_and(same) {
                gpu.record_write(encoder, &self.canvas.tables, &warm_rows(kerr, &disk));
                self.warm = Some((kerr, disk));
            }
        }
        gpu.record_write(encoder, &self.settings, &[uniforms]);
    }
}

fn source(kind: usize) -> String {
    format!(
        "const TURNS: bool = true;\nconst GAS: bool = {};\nconst ROUGH: bool = {};\n{}{}",
        kind > 0,
        kind > 1,
        constants(),
        concat!(
            include_str!("shaders/settings.wgsl"),
            include_str!("shaders/tables.wgsl"),
            include_str!("shaders/rays.wgsl"),
            include_str!("shaders/gas_moves.wgsl"),
            include_str!("shaders/noise.wgsl"),
            include_str!("shaders/gas_disk.wgsl"),
            include_str!("shaders/visible.wgsl"),
            include_str!("shaders/seen.wgsl"),
            include_str!("shaders/refine.wgsl"),
        ),
    )
}

/// Temperatures of the surface of the disk, in even steps of the logarithm of the radius from the
/// horizon to the outer edge.
fn warm_rows(kerr: Kerr, disk: &SoftDisk) -> Vec<[f32; 4]> {
    let (inner, most) = (kerr.horizon(), hottest(kerr));
    (0..ROWS_WARM)
        .map(|row| {
            let part = row as f64 / (ROWS_WARM - 1) as f64;
            let radius = inner * libm::pow(disk.outer / inner, part);
            [disk.effective(kerr, most, radius) as f32, 0.0, 0.0, 0.0]
        })
        .collect()
}

/// How bright a black body looks to an eye, against one of 6500 K.
pub fn brightness(kelvin: f64) -> f64 {
    integrate_blackbody_xyz(kelvin)[1] / integrate_blackbody_xyz(BLACKBODY_T_REF)[1]
}
