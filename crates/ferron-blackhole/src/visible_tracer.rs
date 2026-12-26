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

use bytemuck::{Pod, Zeroable};
use ferron_gpu::GpuContext;
use ferron_view::spectrum::{
    BLACKBODY_T_REF, BlackbodyLut, integrate_blackbody_xyz, xyz_to_rec709_soft,
};

use crate::gas::{SoftDisk, hottest};
use crate::gas_tracer::GasError;
use crate::kerr::r_isco;
use crate::rays::Kerr;
use crate::settings::{Eye, Uniforms};
use crate::sky::{BUCKETS, LARGEST, SkyLook, Stars};
use crate::synchrotron::{BOLTZMANN, PLANCK};

/// `struct SkySettings` in `shaders/sky.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct SkyUniforms {
    size: [u32; 4],
    bright: [f32; 4],
    more: [f32; 4],
    axes: [[f32; 4]; 3],
}

const _: () = assert!(size_of::<SkyUniforms>() == 96);

/// Rows of the tables: how warm the disk is, and how black bodies look.
const ROWS_WARM: usize = 512;
const ROWS_BLACK: usize = 1024;
/// Temperatures of black bodies in kelvin.
const KELVINS: [f64; 2] = [300.0, 400_000.0];
/// How much light one count is worth where stars are added up.
const COUNT: f32 = 1e-5;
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
    size: [u32; 2],
    /// Without a disk, with a smooth one, and with clouds. Each is made when it is needed. The
    /// others of each pick where one ray isn't enough, and look again there.
    pipelines: [Option<[wgpu::ComputePipeline; 3]>; 3],
    find: wgpu::ComputePipeline,
    compose: wgpu::ComputePipeline,
    settings: wgpu::Buffer,
    sky_settings: wgpu::Buffer,
    tables: wgpu::Buffer,
    /// A dispatch for the pixels that get more rays.
    wanted: wgpu::Buffer,
    stars: Stars,
    targets: Targets,
    /// What the table for the disk was made for.
    warm: Option<(Kerr, SoftDisk)>,
}

/// What depends on the size of the picture.
struct Targets {
    glow: wgpu::Buffer,
    fine: wgpu::Buffer,
    /// How many pixels get more rays, and which.
    list: wgpu::Buffer,
    ways: wgpu::Buffer,
    sums: wgpu::Buffer,
    picture: wgpu::Texture,
}

impl Targets {
    fn new(gpu: &GpuContext, size: [u32; 2]) -> Self {
        let count = size[0] * size[1];
        Self {
            glow: gpu.storage_buffer("visible-glow", 4 * count),
            fine: gpu.storage_buffer("visible-fine", 4 * count),
            list: gpu.storage_buffer("visible-list", count + 1),
            ways: gpu.storage_buffer("visible-ways", 4 * count),
            sums: gpu.storage_buffer("visible-sums", 3 * count),
            picture: gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("visible-picture"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: PICTURE,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            }),
        }
    }
}

impl VisibleTracer {
    /// What a device has to allow for pictures of this size.
    pub fn required_limits(width: u32, height: u32) -> wgpu::Limits {
        let plain = wgpu::Limits::default();
        let most = u64::from(width) * u64::from(height) * 16;
        wgpu::Limits {
            max_storage_buffer_binding_size: plain.max_storage_buffer_binding_size.max(most),
            max_buffer_size: plain.max_buffer_size.max(most),
            ..plain
        }
    }

    /// Set up pictures of `size` pixels in front of these stars.
    pub fn new(
        gpu: &GpuContext,
        size: [u32; 2],
        stars: Stars,
        colours: Colours,
    ) -> Result<Self, GasError> {
        check(gpu, size)?;
        let source = format!("{}{}", constants(), include_str!("shaders/sky.wgsl"));
        let uniform = |name: &str, size: usize| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(name),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let tables = gpu.storage_buffer("visible-tables", 4 * (ROWS_WARM + ROWS_BLACK) as u32);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.record_write_at(&mut encoder, &tables, ROWS_WARM, &black_rows(colours));
        gpu.queue.submit(Some(encoder.finish()));
        Ok(Self {
            size,
            pipelines: [None, None, None],
            find: gpu.compute_pipeline(&source, "find_stars"),
            compose: gpu.compute_pipeline(&source, "compose"),
            settings: uniform("visible-settings", size_of::<Uniforms>()),
            sky_settings: uniform("sky-settings", size_of::<SkyUniforms>()),
            tables,
            wanted: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("visible-wanted"),
                size: 12,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            stars,
            targets: Targets::new(gpu, size),
            warm: None,
        })
    }

    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    /// Change the size of the picture. What is in it is lost.
    pub fn resize(&mut self, gpu: &GpuContext, size: [u32; 2]) -> Result<(), GasError> {
        if self.size != size {
            check(gpu, size)?;
            self.size = size;
            self.targets = Targets::new(gpu, size);
        }
        Ok(())
    }

    /// The picture: linear light in the colours of Rec. 709, without an upper end.
    pub fn picture(&self) -> &wgpu::Texture {
        &self.targets.picture
    }

    /// The light of the disk for each pixel as three `f32`, and how much gets through from behind.
    /// From a single ray in the middle of the pixel, without what more rays make of it.
    pub fn glow(&self) -> &wgpu::Buffer {
        &self.targets.glow
    }

    /// For the ray of each pixel, the direction of the sky that it ends in, and the frequency there over that at
    /// the eye. All zero where it doesn't get there.
    pub fn ways(&self) -> &wgpu::Buffer {
        &self.targets.ways
    }

    /// Record a picture into [`VisibleTracer::picture`].
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        view: &VisibleView,
        writes: Writes<'_>,
    ) {
        let kind = match &view.disk {
            None => 0,
            Some(disk) if disk.roughness == 0.0 => 1,
            Some(_) => 2,
        };
        self.write_settings(gpu, encoder, view);
        let [trace, pick, refine] = &*self.pipelines[kind].get_or_insert_with(|| {
            ["visible", "pick", "refine"].map(|entry| gpu.compute_pipeline(&source(kind), entry))
        });
        let targets = &self.targets;
        let all = [
            (0, &self.settings),
            (1, &self.tables),
            (2, &targets.glow),
            (3, &targets.ways),
            (4, &targets.fine),
            (5, &targets.list),
            (6, &self.wanted),
        ];
        let groups = self.size.map(|side| side.div_ceil(8));
        let group = gpu.bind_group(trace, &all[..4]);
        run(encoder, "visible-rays", trace, &group, writes.rays, groups);
        // Without a disk there is nothing that is thinner than a pixel, but for the stars.
        let glow = if view.disk.is_some() {
            gpu.record_write(encoder, &self.wanted, &[0_u32, 0, 1]);
            encoder.clear_buffer(&targets.list, 0, Some(4));
            let group = gpu.bind_group(pick, &[all[0], all[2], all[4], all[5], all[6]]);
            run(encoder, "visible-pick", pick, &group, None, groups);
            let group = gpu.bind_group(refine, &[all[0], all[1], all[4], all[5]]);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("visible-refine"),
                timestamp_writes: writes.refine,
            });
            pass.set_pipeline(refine);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups_indirect(&self.wanted, 0);
            &targets.fine
        } else {
            &targets.glow
        };

        encoder.clear_buffer(&targets.sums, 0, None);
        if view.sky.is_some_and(|sky| sky.stars > 0.0) {
            let group = gpu.bind_group(
                &self.find,
                &[
                    (0, &self.sky_settings),
                    (1, &self.tables),
                    (2, glow),
                    (3, &targets.ways),
                    (4, &self.stars.stars),
                    (5, &self.stars.buckets),
                    (6, &self.stars.list),
                    (7, &targets.sums),
                ],
            );
            run(
                encoder,
                "visible-stars",
                &self.find,
                &group,
                writes.stars,
                groups,
            );
        }

        let view = targets.picture.create_view(&Default::default());
        let mut entries: Vec<wgpu::BindGroupEntry> = [
            (0, &self.sky_settings),
            (1, &self.tables),
            (2, glow),
            (3, &targets.ways),
            (7, &targets.sums),
        ]
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .to_vec();
        entries.push(wgpu::BindGroupEntry {
            binding: 8,
            resource: wgpu::BindingResource::TextureView(&view),
        });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("visible-compose"),
            layout: &self.compose.get_bind_group_layout(0),
            entries: &entries,
        });
        let groups = self.size.map(|side| side.div_ceil(8));
        run(
            encoder,
            "visible-compose",
            &self.compose,
            &group,
            writes.compose,
            groups,
        );
    }

    fn write_settings(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        view: &VisibleView,
    ) {
        let kerr = view.kerr;
        let reach = view.disk.map_or(20.0, |disk| 1.05 * disk.outer);
        let mut uniforms = Uniforms::seen_from(kerr, &view.eye, self.size, reach, view.fineness);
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
                gpu.record_write(encoder, &self.tables, &warm_rows(kerr, &disk));
                self.warm = Some((kerr, disk));
            }
        }
        gpu.record_write(encoder, &self.settings, &[uniforms]);
        let look = view.sky.unwrap_or(SkyLook {
            turn: glam::DMat3::IDENTITY,
            stars: 0.0,
            milky_way: 0.0,
        });
        let axes = look.turn.transpose();
        let sky = SkyUniforms {
            size: [self.size[0], self.size[1], 0, 0],
            bright: [look.stars as f32, look.milky_way as f32, COUNT, 0.6],
            more: [self.stars.mean as f32, 0.0, 0.0, 0.0],
            axes: [axes.x_axis, axes.y_axis, axes.z_axis]
                .map(|axis| axis.extend(0.0).as_vec4().to_array()),
        };
        gpu.record_write(encoder, &self.sky_settings, &[sky]);
    }
}

fn check(gpu: &GpuContext, size: [u32; 2]) -> Result<(), GasError> {
    if size.contains(&0) {
        return Err(GasError::NoPixels);
    }
    gpu.require_limits(&VisibleTracer::required_limits(size[0], size[1]))?;
    Ok(())
}

fn run(
    encoder: &mut wgpu::CommandEncoder,
    name: &str,
    pipeline: &wgpu::ComputePipeline,
    group: &wgpu::BindGroup,
    writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    groups: [u32; 2],
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(name),
        timestamp_writes: writes,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups(groups[0], groups[1], 1);
}

fn constants() -> String {
    format!(
        "const ROWS_WARM: u32 = {ROWS_WARM}u;\n\
         const FIRST_WARM: u32 = 0u;\n\
         const ROWS_BLACK: u32 = {ROWS_BLACK}u;\n\
         const FIRST_BLACK: u32 = {ROWS_WARM}u;\n\
         const LOWEST_KELVIN: f32 = {:?};\n\
         const RANGE_KELVIN: f32 = {:?};\n\
         const BUCKETS: u32 = {BUCKETS}u;\n\
         const LARGEST: f32 = {LARGEST:?};\n",
        libm::log(KELVINS[0]),
        libm::log(KELVINS[1] / KELVINS[0]),
    )
}

fn source(kind: usize) -> String {
    format!(
        "const TURNS: bool = true;\nconst GAS: bool = {};\nconst ROUGH: bool = {};\n{}{}{}{}{}{}",
        kind > 0,
        kind > 1,
        constants(),
        include_str!("shaders/settings.wgsl"),
        include_str!("shaders/rays.wgsl"),
        include_str!("shaders/gas_moves.wgsl"),
        include_str!("shaders/gas_disk.wgsl"),
        include_str!("shaders/visible.wgsl"),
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

/// Logarithms of red, green and blue of black bodies, in even steps of that of the temperature.
fn black_rows(colours: Colours) -> Vec<[f32; 4]> {
    let table = BlackbodyLut::build();
    (0..ROWS_BLACK)
        .map(|row| {
            let part = row as f64 / (ROWS_BLACK - 1) as f64;
            let kelvin = KELVINS[0] * libm::pow(KELVINS[1] / KELVINS[0], part);
            let light = match colours {
                Colours::Eye => {
                    let xyz = table.sample_xyz(kelvin).map(|part| part / table.y_ref);
                    xyz_to_rec709_soft(xyz)
                }
                Colours::One(frequency) => [planck_against(frequency, kelvin); 3],
            };
            let [red, green, blue] = light.map(|part| libm::log(part.max(1e-30)) as f32);
            [red, green, blue, 0.0]
        })
        .collect()
}

/// A black body at one frequency against one of 6500 K.
fn planck_against(frequency: f64, kelvin: f64) -> f64 {
    let share = |kelvin: f64| libm::expm1(PLANCK * frequency / (BOLTZMANN * kelvin));
    share(BLACKBODY_T_REF) / share(kelvin)
}

/// How bright a black body looks to an eye, against one of 6500 K.
pub fn brightness(kelvin: f64) -> f64 {
    integrate_blackbody_xyz(kelvin)[1] / integrate_blackbody_xyz(BLACKBODY_T_REF)[1]
}
