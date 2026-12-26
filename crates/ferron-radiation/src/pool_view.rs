//! Pictures of the glow around the fuel of a reactor, on the graphics card.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, RANDOM, wgpu};

use crate::pool::{BAND, COARSE, COARSE_CELLS, FINE, FINE_CELLS, REACH};
use crate::{HC, Matter, Pool, RadiationError};

/// Colours of the light by how far it went through water, and how much further \[m\] each is.
const COLOURS: usize = 256;
const COLOUR_STEP: f64 = 0.1;

/// The colour of Cherenkov light after ways through water that are longer and longer, with a brightness
/// of 1 at first, and how many lumens that is for a photon. `eye` turns a wavelength \[nm\] into a colour
/// whose middle part is its brightness, 1 for green, and `screen` what is left of the sum of all into
/// what a screen shows.
fn colours(
    eye: impl Fn(f64) -> [f64; 3],
    screen: impl Fn([f64; 3]) -> [f64; 3],
) -> Result<(Vec<[f32; 4]>, f64), RadiationError> {
    let water = Matter::water();
    let optics = water
        .optics
        .as_ref()
        .ok_or(RadiationError::Settings("water is clear"))?;
    let waves: Vec<(f64, f64, [f64; 3])> = (0..70)
        .map(|i| {
            let nm = BAND[0] + (f64::from(i) + 0.5) * (BAND[1] - BAND[0]) / 70.0;
            let row = optics.at(nm);
            // The electrons are about as fast as light in empty space.
            let photons = (1.0 - 1.0 / (row.index * row.index)) / (nm * nm);
            (row.absorb, photons, eye(nm).map(|v| 683.0 * v * joule(nm)))
        })
        .collect();
    let all: f64 = waves.iter().map(|(_, photons, _)| photons).sum();
    let rows: Vec<[f64; 3]> = (0..COLOURS)
        .map(|i| {
            let far = i as f64 * COLOUR_STEP;
            let mut sum = [0.0; 3];
            for (absorb, photons, colour) in &waves {
                let left = photons / all * libm::exp(-absorb * far);
                for (sum, colour) in sum.iter_mut().zip(colour) {
                    *sum += left * colour;
                }
            }
            sum
        })
        .collect();
    let lumens = rows[0][1];
    let rows = rows.iter().map(|row| {
        let [r, g, b] = screen(row.map(|v| v / lumens)).map(|v| v as f32);
        [r, g, b, 0.0]
    });
    Ok((rows.collect(), lumens))
}

/// The energy of a photon \[J\].
fn joule(nm: f64) -> f64 {
    HC / (nm * 1e-7) * 1.602_176_634e-13
}

/// `Camera` in `pool.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuSettings {
    /// From places on the picture, −1 to 1 with y up, to directions.
    right: [f32; 3],
    seed: u32,
    up: [f32; 3],
    first: u32,
    ahead: [f32; 3],
    rays: u32,
    eye: [f32; 3],
    bounces: u32,
    size: [u32; 2],
    colour_step: f32,
    rods: u32,
    pool: [f32; 4],
    rod: [f32; 4],
    plate: [f32; 4],
    fine: [f32; 2],
    fine_cells: [u32; 2],
    coarse: [f32; 2],
    coarse_cells: [u32; 2],
    albedo: [f32; 4],
}

const _: () = assert!(size_of::<GpuSettings>() == 176);

/// Where a picture is taken from. Directions are those of [`Pool`], with z up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eye {
    pub at: [f32; 3],
    pub ahead: [f32; 3],
    /// To the right edge and the upper edge, for an `ahead` with a length of 1.
    pub right: [f32; 3],
    pub up: [f32; 3],
}

/// Pictures of the glow. Light starts in the water, is swallowed by it on its way, and is thrown back by
/// rods, plates and walls. It isn't scattered by the water, which would turn 1 to 3% of it on a metre.
pub struct PoolRenderer {
    pool: Pool,
    pipeline: wgpu::ComputePipeline,
    settings: wgpu::Buffer,
    rods: wgpu::Buffer,
    colours: wgpu::Buffer,
    glow: wgpu::Buffer,
    /// Lumens of the light for each photon where it starts.
    lumens: f64,
    /// The share of light that rods, plates, walls and the floor throw back.
    pub albedo: [f32; 4],
    /// How often light may meet something.
    pub bounces: u32,
    pub seed: u32,
    /// The sum of all rays for each pixel, and the picture.
    picture: Option<(wgpu::Buffer, wgpu::Texture, Eye)>,
    rays: u32,
}

impl PoolRenderer {
    /// `eye` turns a wavelength \[nm\] into a colour whose middle part is its brightness, 1 for green (CIE
    /// XYZ), and `screen` turns sums of those into linear colours of a screen.
    ///
    /// # Errors
    ///
    /// Never for water as it is here.
    pub fn new(
        gpu: &GpuContext,
        pool: Pool,
        eye: impl Fn(f64) -> [f64; 3],
        screen: impl Fn([f64; 3]) -> [f64; 3],
    ) -> Result<Self, RadiationError> {
        let (colours, lumens) = colours(eye, screen)?;
        let rods: Vec<[f32; 4]> = pool
            .rods()
            .iter()
            .map(|[x, y]| [*x as f32, *y as f32, 0.0, 0.0])
            .collect();
        let uniform = |label, size: usize| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let source = format!("{}{RANDOM}", include_str!("shaders/pool.wgsl"));
        let this = Self {
            pool,
            pipeline: gpu.compute_pipeline(&source, "look"),
            settings: uniform("camera", size_of::<GpuSettings>()),
            rods: uniform("rods", 128 * 16),
            colours: uniform("colours", COLOURS * 16),
            glow: gpu.storage_buffer("glow", glow_cells() as u32),
            lumens,
            albedo: [0.55, 0.6, 0.5, 0.35],
            bounces: 5,
            seed: 1,
            picture: None,
            rays: 0,
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.record_write(&mut encoder, &this.rods, &rods);
        gpu.record_write(&mut encoder, &this.colours, &colours);
        gpu.queue.submit(Some(encoder.finish()));
        Ok(this)
    }

    /// Lumens of a number of photons in a second.
    pub fn lumens(&self, photons: f64) -> f64 {
        self.lumens * photons
    }

    /// Show the light of [`Glow::density`](crate::Glow::density). The picture begins again.
    pub fn light(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, density: &[f32]) {
        gpu.record_write(encoder, &self.glow, &density[..glow_cells()]);
        self.rays = 0;
    }

    /// Rays through each pixel so far.
    pub fn rays(&self) -> u32 {
        self.rays
    }

    /// Follow more rays through each pixel. Pictures of up to 3840 by 2160 pixels work on every device.
    /// Multiply the colours with [`Self::lumens`] of the number of
    /// gamma rays in a second to have candela for each square metre.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        eye: Eye,
        size: [u32; 2],
        rays: u32,
    ) -> &wgpu::Texture {
        self.picture.take_if(|(_, picture, before)| {
            [picture.width(), picture.height()] != size || *before != eye
        });
        if self.picture.is_none() {
            let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("pool"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let sums = gpu.storage_buffer("sums of rays", 4 * size[0] * size[1]);
            self.picture = Some((sums, texture, eye));
            self.rays = 0;
        }
        let pool = &self.pool;
        let settings = GpuSettings {
            right: eye.right,
            seed: self.seed,
            up: eye.up,
            first: self.rays,
            ahead: eye.ahead,
            rays,
            eye: eye.at,
            bounces: self.bounces,
            size,
            colour_step: COLOUR_STEP as f32,
            rods: pool.rods().len() as u32,
            pool: [pool.radius, pool.floor, pool.surface, 1.335].map(|v| v as f32),
            rod: [pool.rod[1], pool.half[2], 0.0, 0.0].map(|v| v as f32),
            plate: [pool.plate[0], pool.plate[1], pool.plate[2], 0.0].map(|v| v as f32),
            fine: FINE.map(|v| v as f32),
            fine_cells: FINE_CELLS.map(|v| v as u32),
            coarse: [COARSE, REACH].map(|v| v as f32),
            coarse_cells: COARSE_CELLS.map(|v| v as u32),
            albedo: self.albedo,
        };
        gpu.record_write(encoder, &self.settings, &[settings]);
        let (sums, texture, _) = self.picture.as_ref().expect("it was just made");
        let view = texture.create_view(&Default::default());
        let buffers = [&self.settings, &self.rods, &self.colours, &self.glow, sums];
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
            .iter()
            .enumerate()
            .map(|(i, buffer)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: 5,
            resource: wgpu::BindingResource::TextureView(&view),
        });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pool"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        if rays > 0 {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        }
        self.rays += rays;
        texture
    }
}

fn glow_cells() -> usize {
    FINE_CELLS[0] * FINE_CELLS[0] * FINE_CELLS[1] + COARSE_CELLS[0] * COARSE_CELLS[1]
}
