//! What pictures for an eye end in: the light of gas for each pixel, where on the sky each ray ends,
//! and the passes that put stars and the Milky Way behind it.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::GpuContext;
use ferron_view::spectrum::{BLACKBODY_T_REF, BlackbodyLut, xyz_to_rec709_soft};

use crate::gas_tracer::GasError;
use crate::refine::Room;
use crate::sky::{BUCKETS, LARGEST, SkyLook, Stars};
use crate::synchrotron::{BOLTZMANN, PLANCK};
use crate::visible_tracer::{Colours, PICTURE, Writes};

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

/// Rows of the tables: how warm disks are, and how black bodies look.
pub(crate) const ROWS_WARM: usize = 512;
const ROWS_BLACK: usize = 1024;
/// Temperatures of black bodies in kelvin.
const KELVINS: [f64; 2] = [300.0, 400_000.0];
/// How much light one count is worth where stars are added up.
const COUNT: f32 = 1e-5;

/// A picture on its way.
pub(crate) struct Canvas {
    pub size: [u32; 2],
    /// Red, green and blue of the gas for the ray of each pixel, and how much gets through.
    pub glow: wgpu::Buffer,
    /// The same with more rays where they are needed.
    pub fine: Room,
    /// Where on the sky each ray ends.
    pub ways: wgpu::Buffer,
    /// Free rows first, for how warm a disk is.
    pub tables: wgpu::Buffer,
    pub picture: wgpu::Texture,
    sums: wgpu::Buffer,
    settings: wgpu::Buffer,
    find: wgpu::ComputePipeline,
    compose: wgpu::ComputePipeline,
    stars: Stars,
}

impl Canvas {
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

    pub fn new(
        gpu: &GpuContext,
        size: [u32; 2],
        stars: Stars,
        colours: Colours,
    ) -> Result<Self, GasError> {
        check(gpu, size)?;
        let source = format!("{}{}", constants(), include_str!("shaders/sky.wgsl"));
        let tables = gpu.storage_buffer("visible-tables", 4 * (ROWS_WARM + ROWS_BLACK) as u32);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.record_write_at(&mut encoder, &tables, ROWS_WARM, &black_rows(colours));
        gpu.queue.submit(Some(encoder.finish()));
        let [glow, ways, sums] = buffers(gpu, size);
        Ok(Self {
            size,
            glow,
            fine: Room::new(gpu, size),
            ways,
            tables,
            picture: texture(gpu, size),
            sums,
            settings: uniform(gpu, "sky-settings", size_of::<SkyUniforms>()),
            find: gpu.compute_pipeline(&source, "find_stars"),
            compose: gpu.compute_pipeline(&source, "compose"),
            stars,
        })
    }

    pub fn resize(&mut self, gpu: &GpuContext, size: [u32; 2]) -> Result<(), GasError> {
        if self.size != size {
            check(gpu, size)?;
            self.size = size;
            [self.glow, self.ways, self.sums] = buffers(gpu, size);
            self.fine = Room::new(gpu, size);
            self.picture = texture(gpu, size);
        }
        Ok(())
    }

    /// Groups of 8 x 8 pixels.
    pub fn groups(&self) -> [u32; 2] {
        self.size.map(|side| side.div_ceil(8))
    }

    /// Put the sky behind the gas. `fine` says if the picture with more rays is there.
    pub fn finish(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        fine: bool,
        sky: Option<SkyLook>,
        writes: Writes<'_>,
    ) {
        let look = sky.unwrap_or(SkyLook {
            turn: glam::DMat3::IDENTITY,
            stars: 0.0,
            milky_way: 0.0,
        });
        let axes = look.turn.transpose();
        let settings = SkyUniforms {
            size: [self.size[0], self.size[1], 0, 0],
            bright: [look.stars as f32, look.milky_way as f32, COUNT, 0.6],
            more: [self.stars.mean as f32, 0.0, 0.0, 0.0],
            axes: [axes.x_axis, axes.y_axis, axes.z_axis]
                .map(|axis| axis.extend(0.0).as_vec4().to_array()),
        };
        gpu.record_write(encoder, &self.settings, &[settings]);

        let glow = if fine { &self.fine.light } else { &self.glow };
        let groups = self.groups();
        encoder.clear_buffer(&self.sums, 0, None);
        if look.stars > 0.0 {
            let group = gpu.bind_group(
                &self.find,
                &[
                    (0, &self.settings),
                    (1, &self.tables),
                    (2, glow),
                    (3, &self.ways),
                    (4, &self.stars.stars),
                    (5, &self.stars.buckets),
                    (6, &self.stars.list),
                    (7, &self.sums),
                ],
            );
            let name = "visible-stars";
            run(encoder, name, &self.find, &[&group], writes.stars, groups);
        }

        let view = self.picture.create_view(&Default::default());
        let mut entries: Vec<wgpu::BindGroupEntry> = [
            (0, &self.settings),
            (1, &self.tables),
            (2, glow),
            (3, &self.ways),
            (7, &self.sums),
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
        let name = "visible-compose";
        run(
            encoder,
            name,
            &self.compose,
            &[&group],
            writes.compose,
            groups,
        );
    }
}

fn check(gpu: &GpuContext, size: [u32; 2]) -> Result<(), GasError> {
    if size.contains(&0) {
        return Err(GasError::NoPixels);
    }
    gpu.require_limits(&Canvas::required_limits(size[0], size[1]))?;
    Ok(())
}

fn buffers(gpu: &GpuContext, size: [u32; 2]) -> [wgpu::Buffer; 3] {
    [
        ("visible-glow", 4),
        ("visible-ways", 4),
        ("visible-sums", 3),
    ]
    .map(|(name, parts)| gpu.storage_buffer(name, parts * size[0] * size[1]))
}

fn texture(gpu: &GpuContext, size: [u32; 2]) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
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
    })
}

/// A buffer for settings.
pub(crate) fn uniform(gpu: &GpuContext, name: &str, size: usize) -> wgpu::Buffer {
    gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(name),
        size: size as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Record one pass.
pub(crate) fn run(
    encoder: &mut wgpu::CommandEncoder,
    name: &str,
    pipeline: &wgpu::ComputePipeline,
    bound: &[&wgpu::BindGroup],
    writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    groups: [u32; 2],
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(name),
        timestamp_writes: writes,
    });
    pass.set_pipeline(pipeline);
    for (index, group) in bound.iter().enumerate() {
        pass.set_bind_group(index as u32, *group, &[]);
    }
    pass.dispatch_workgroups(groups[0], groups[1], 1);
}

/// What the shaders need to know of the tables and the stars.
pub(crate) fn constants() -> String {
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
