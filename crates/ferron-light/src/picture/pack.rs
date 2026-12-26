//! Pictures on their way to the graphics card: `pack.wgsl` makes the numbers for shaders from them, and
//! smaller ones for things far away, and packs them.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::GpuContext;
use wgpu::util::DeviceExt;

use super::{Picture, Recipe};
use crate::LightError;
use crate::bands::OF_COLOUR;

/// What the numbers of a texture are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// Light in four bands.
    Colours,
    /// Two numbers.
    Pairs,
    /// One.
    Singles,
}

impl Kind {
    pub const ALL: [Self; 3] = [Self::Colours, Self::Pairs, Self::Singles];

    /// `Job::row` counts in blocks of 4x4 pixels: how many bytes each has.
    fn block(self) -> u32 {
        if self == Self::Singles { 8 } else { 16 }
    }

    /// The same for a pixel that isn't packed.
    fn pixel(self) -> u32 {
        match self {
            Self::Colours => 4,
            Self::Pairs => 2,
            Self::Singles => 1,
        }
    }

    pub fn format(self, packed: bool) -> wgpu::TextureFormat {
        match (self, packed) {
            (Self::Colours, true) => wgpu::TextureFormat::Bc7RgbaUnormSrgb,
            (Self::Pairs, true) => wgpu::TextureFormat::Bc5RgUnorm,
            (Self::Singles, true) => wgpu::TextureFormat::Bc4RUnorm,
            (Self::Colours, false) => wgpu::TextureFormat::Rgba8UnormSrgb,
            (Self::Pairs, false) => wgpu::TextureFormat::Rg8Unorm,
            (Self::Singles, false) => wgpu::TextureFormat::R8Unorm,
        }
    }
}

/// Whether the card can read packed pictures, and the program asked for it.
pub(super) fn can_pack(gpu: &GpuContext) -> bool {
    gpu.device
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
}

/// `Job` in `pack.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Job {
    size: [u32; 2],
    side: u32,
    recipe: u32,
    row: u32,
    room: [u32; 3],
}

const _: () = assert!(size_of::<Job>() == 32);

/// Where a finished layer goes.
pub(super) struct Target<'a> {
    pub texture: &'a wgpu::Texture,
    pub layer: u32,
    pub kind: Kind,
    /// Its side is so many halvings below that of the job.
    pub skip: u32,
}

/// The programs, and room to work in.
pub(super) struct Packer {
    packed: bool,
    layout: wgpu::BindGroupLayout,
    start: wgpu::ComputePipeline,
    half: wgpu::ComputePipeline,
    finish: [wgpu::ComputePipeline; 3],
    /// For the pixels of a picture.
    pixels: wgpu::Buffer,
    /// For packed blocks.
    blocks: wgpu::Buffer,
    /// The numbers of a layer in all sizes.
    levels: wgpu::Texture,
    /// Bytes on their way since the card was done with everything.
    waiting: u64,
}

/// The card has to finish its work when so many bytes are on their way, or they need too much memory.
const MOST_WAITING: u64 = 256 << 20;

impl Packer {
    /// `packed` is for a card that can read packed pictures.
    pub fn new(gpu: &GpuContext, packed: bool) -> Self {
        let device = &gpu.device;
        let rows: Vec<String> = OF_COLOUR
            .iter()
            .map(|row| {
                let [r, g, b] = row.map(|v| v as f32);
                format!("vec3<f32>({r:?}, {g:?}, {b:?})")
            })
            .collect();
        // Rows of ours are columns there, so a vector goes before the matrix.
        let source = format!("const OF_COLOUR = mat4x3<f32>({});\n", rows.join(", "))
            + include_str!("../shaders/pack.wgsl");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("light-pack"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let storage = |read_only| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("light-pack"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(1, storage(true)),
                entry(
                    2,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(
                    3,
                    wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                ),
                entry(4, storage(false)),
            ],
        });
        let pipelines = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("light-pack"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipelines),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let finish = if packed {
            ["colours", "pairs", "singles"]
        } else {
            ["plain_colours", "plain_pairs", "plain_singles"]
        };
        Self {
            packed,
            start: pipeline("start"),
            half: pipeline("half"),
            finish: finish.map(pipeline),
            layout,
            pixels: buffer(gpu, 4, wgpu::BufferUsages::COPY_DST),
            blocks: buffer(gpu, 4, wgpu::BufferUsages::COPY_SRC),
            levels: levels(gpu, 1),
            waiting: 0,
        }
    }

    /// Make a square of `side` pixels from a picture, and all smaller ones, and copy them to where they
    /// belong.
    pub fn bring(
        &mut self,
        gpu: &GpuContext,
        recipe: Recipe,
        picture: &Picture,
        side: u32,
        targets: &[Target<'_>],
    ) -> Result<(), LightError> {
        let bytes: &[u8] = bytemuck::cast_slice(&picture.pixels);
        let limits = gpu.device.limits();
        if bytes.len() as u64 > limits.max_storage_buffer_binding_size {
            return Err(LightError::Picture(format!(
                "{} x {} pixels are more than the device takes at once",
                picture.size[0], picture.size[1]
            )));
        }
        if self.waiting > MOST_WAITING {
            gpu.wait_idle()?;
            self.waiting = 0;
        }
        self.waiting += bytes.len() as u64;
        if self.pixels.size() < bytes.len() as u64 {
            self.pixels = buffer(gpu, bytes.len() as u64, wgpu::BufferUsages::COPY_DST);
        }
        if self.levels.width() != side {
            self.levels = levels(gpu, side);
        }
        let most = targets
            .iter()
            .map(|target| self.size(target.kind, side >> target.skip).2)
            .max()
            .unwrap_or(4);
        if self.blocks.size() < most {
            self.blocks = buffer(gpu, most, wgpu::BufferUsages::COPY_SRC);
        }

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("light-pack"),
            });
        gpu.record_write(&mut encoder, &self.pixels, bytes);
        let job = |side, row| Job {
            size: picture.size,
            side,
            recipe: recipe.number(),
            row,
            room: [0; 3],
        };
        let count = side.ilog2() + 1;
        for level in 0..count {
            let pipeline = if level == 0 { &self.start } else { &self.half };
            // The first program doesn't read a texture, but gets one that it doesn't write.
            let from = if level == 0 { 1 } else { level - 1 };
            let side = side >> level;
            self.run(
                gpu,
                &mut encoder,
                pipeline,
                job(side, 0),
                [from, level],
                side.div_ceil(8),
            );
        }
        for target in targets {
            let pipeline = &self.finish[target.kind as usize];
            for level in target.skip..count {
                let side = side >> level;
                let (row, rows, _) = self.size(target.kind, side);
                // Another level than the one that is read.
                let other = if level == 0 { 1 } else { 0 };
                self.run(
                    gpu,
                    &mut encoder,
                    pipeline,
                    job(side, row / 4),
                    [level, other],
                    side.div_ceil(16),
                );
                let wide = if self.packed {
                    side.next_multiple_of(4)
                } else {
                    side
                };
                encoder.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: &self.blocks,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(row),
                            rows_per_image: Some(rows),
                        },
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: target.texture,
                        mip_level: level - target.skip,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: target.layer,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: wide,
                        height: wide,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
        gpu.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Bytes in a row, rows, and bytes in all for a square of `side` pixels.
    fn size(&self, kind: Kind, side: u32) -> (u32, u32, u64) {
        let blocks = side.div_ceil(4);
        let (row, rows) = if self.packed {
            (blocks * kind.block(), blocks)
        } else {
            (4 * blocks * kind.pixel(), 4 * blocks)
        };
        let row = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        (row, rows, u64::from(row) * u64::from(rows))
    }

    /// Run a program that reads and writes some of the levels, `[from, to]`.
    fn run(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        job: Job,
        levels: [u32; 2],
        groups: u32,
    ) {
        let settings = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("light-pack"),
                contents: bytemuck::bytes_of(&job),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let views = levels.map(|level| {
            self.levels.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        });
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("light-pack"),
            layout: &self.layout,
            entries: &[
                entry(0, settings.as_entire_binding()),
                entry(1, self.pixels.as_entire_binding()),
                entry(2, wgpu::BindingResource::TextureView(&views[0])),
                entry(3, wgpu::BindingResource::TextureView(&views[1])),
                entry(4, self.blocks.as_entire_binding()),
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("light-pack"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups, groups, 1);
    }
}

fn buffer(gpu: &GpuContext, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("light-pack"),
        size,
        usage: wgpu::BufferUsages::STORAGE | usage,
        mapped_at_creation: false,
    })
}

/// Room for the numbers of a layer in all sizes, two at least.
fn levels(gpu: &GpuContext, side: u32) -> wgpu::Texture {
    let side = side.max(2);
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("light-pack"),
        size: wgpu::Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 1,
        },
        mip_level_count: side.ilog2() + 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    })
}
