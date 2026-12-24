//! Drawing a field in space straight from its GPU buffer: as a fog that is thick where the field
//! is strong, on sheets through it, and on the things that stand in it.

use bytemuck::{Pod, Zeroable};
use ferron_core::glam::Vec3;
use ferron_gpu::GpuContext;

use crate::camera::{Camera, Picture};
use crate::fields::{LOOKS, Look, Scale, cover, covering, raw_looks, raw_ramp, written};
use crate::ramps::{RAMP, Ramp};

/// How a field in space looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumeStyle<'a> {
    /// What the numbers mean.
    pub scale: Scale,
    /// Colours from the lowest to the highest.
    pub ramp: &'a Ramp,
    /// How much fog there is where the field is strongest, for each unit of length. 0 for none.
    pub density: f32,
    /// Where there are sheets across x, y and z that show the field.
    pub sheets: [Option<f32>; 3],
    /// How the things in the cells look, by their numbers. Those that are missing don't show.
    pub looks: &'a [Look],
    /// Whether things have the colour of the field in them, such as their temperature, instead of
    /// their own.
    pub by_value: bool,
    /// Linear sRGB colour behind everything.
    pub background: [f32; 3],
}

/// Where the numbers of a field in space are.
#[derive(Clone, Copy, Debug)]
pub struct VolumeBuffers<'a> {
    /// One `f32` for each cell. x goes fastest, and z slowest.
    pub values: &'a wgpu::Buffer,
    /// How many `f32` come before them.
    pub first: u32,
    /// What is in each cell, as in [`FieldBuffers`](crate::fields::FieldBuffers).
    pub cells: &'a wgpu::Buffer,
    /// How many cells there are along each axis. The first one starts at 0.
    pub size: [u32; 3],
    /// How wide a cell is.
    pub spacing: f32,
}

/// `Load` in `volume_load.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Load {
    size: [u32; 3],
    first: u32,
}

/// `Volume` in `volume.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    back: [[f32; 4]; 4],
    eye: [f32; 3],
    spacing: f32,
    size: [f32; 3],
    density: f32,
    picture: [f32; 2],
    kind: u32,
    low: f32,
    background: [f32; 3],
    high: f32,
    sheets: [f32; 3],
    by_value: u32,
}

const _: () = assert!(size_of::<Uniform>() == 144);

/// Draws fields in space.
pub struct VolumeRenderer {
    copy: wgpu::ComputePipeline,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    load: wgpu::Buffer,
    uniform: wgpu::Buffer,
    looks: wgpu::Buffer,
    ramp: wgpu::Buffer,
    /// The field and the things in it, made again if the size changes.
    textures: Option<[wgpu::Texture; 2]>,
}

impl VolumeRenderer {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("volume-load"),
                source: wgpu::ShaderSource::Wgsl(include_str!("shaders/volume_load.wgsl").into()),
            });
        let copy = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("volume-load"),
                layout: None,
                module: &shader,
                entry_point: Some("copy"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let [storage, uniform] = [wgpu::BufferUsages::STORAGE, wgpu::BufferUsages::UNIFORM];
        Self {
            copy,
            pipeline: covering(gpu, "volume", include_str!("shaders/volume.wgsl"), format),
            sampler: gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("volume"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            load: written(gpu, "volume-load", size_of::<Load>(), uniform),
            uniform: written(gpu, "volume", size_of::<Uniform>(), uniform),
            looks: written(gpu, "looks", LOOKS * 16, storage),
            ramp: written(gpu, "ramp", RAMP * 16, storage),
            textures: None,
        }
    }

    /// Record a picture of a field. The camera has to be one in space, and the grid can't have
    /// more than 2048 cells along an axis.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        camera: &Camera,
        style: &VolumeStyle<'_>,
        field: VolumeBuffers<'_>,
    ) {
        if matches!(camera, Camera::Flat { .. }) {
            return;
        }
        let size = field.size;
        if let Some([texture, _]) = &self.textures
            && [
                texture.width(),
                texture.height(),
                texture.depth_or_array_layers(),
            ] != size
        {
            self.textures = None;
        }
        let views = self
            .textures
            .get_or_insert_with(|| {
                [
                    ("volume-field", wgpu::TextureFormat::Rgba16Float),
                    ("volume-things", wgpu::TextureFormat::Rgba8Unorm),
                ]
                .map(|(label, format)| {
                    gpu.device.create_texture(&wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d {
                            width: size[0],
                            height: size[1],
                            depth_or_array_layers: size[2],
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D3,
                        format,
                        usage: wgpu::TextureUsages::STORAGE_BINDING
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                })
            })
            .each_ref()
            .map(|texture| texture.create_view(&wgpu::TextureViewDescriptor::default()));

        let load = Load {
            size,
            first: field.first,
        };
        gpu.record_write(encoder, &self.load, &[load]);
        gpu.record_write(encoder, &self.looks, &raw_looks(style.looks));
        gpu.record_write(encoder, &self.ramp, &raw_ramp(style.ramp));
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("volume-load"),
            layout: &self.copy.get_bind_group_layout(0),
            entries: &[
                entry(0, self.load.as_entire_binding()),
                entry(1, field.values.as_entire_binding()),
                entry(2, field.cells.as_entire_binding()),
                entry(3, self.looks.as_entire_binding()),
                entry(4, wgpu::BindingResource::TextureView(&views[0])),
                entry(5, wgpu::BindingResource::TextureView(&views[1])),
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("volume-load"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.copy);
        pass.set_bind_group(0, &group, &[]);
        let [x, y, z] = size.map(|cells| cells.div_ceil(4));
        pass.dispatch_workgroups(x, y, z);
        drop(pass);

        let view = camera.view();
        let projection = camera.projection(target.width as f32 / target.height as f32);
        let (kind, low, high) = style.scale.raw();
        let uniform = Uniform {
            back: (projection * view).inverse().to_cols_array_2d(),
            eye: view.inverse().transform_point3(Vec3::ZERO).to_array(),
            spacing: field.spacing,
            size: size.map(|cells| cells as f32 * field.spacing),
            density: style.density,
            picture: [target.width as f32, target.height as f32],
            kind,
            low,
            background: style.background,
            high,
            sheets: style.sheets.map(|at| at.unwrap_or(-1.0)),
            by_value: u32::from(style.by_value),
        };
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("volume"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, self.uniform.as_entire_binding()),
                entry(1, wgpu::BindingResource::TextureView(&views[0])),
                entry(2, wgpu::BindingResource::TextureView(&views[1])),
                entry(3, wgpu::BindingResource::Sampler(&self.sampler)),
                entry(4, self.ramp.as_entire_binding()),
            ],
        });
        cover(encoder, "volume", target.view, &self.pipeline, &group);
    }
}

#[cfg(test)]
mod tests {
    use ferron_gpu::read_rgba8_texture;
    use wgpu::util::DeviceExt as _;

    use super::*;
    use crate::ramps;

    const SIZE: u32 = 65;

    /// A cube of 16 cells that is 4 wide, from the front.
    fn draw(
        style: &VolumeStyle<'_>,
        value: impl Fn(Vec3) -> f32,
        cell: impl Fn(Vec3) -> u32,
    ) -> Vec<[u8; 4]> {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let storage = |contents: &[u8]| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };
        let places = (0..16 * 16 * 16).map(|i| {
            let at = Vec3::new((i % 16) as f32, (i / 16 % 16) as f32, (i / 256) as f32);
            (at + 0.5) * 0.25
        });
        let values: Vec<f32> = places.clone().map(value).collect();
        let cells: Vec<u32> = places.map(cell).collect();
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        VolumeRenderer::new(&gpu, target.format()).encode(
            &gpu,
            &mut encoder,
            Picture {
                view: &target.create_view(&Default::default()),
                width: SIZE,
                height: SIZE,
            },
            &Camera::Orbit {
                target: Vec3::splat(2.0),
                distance: 40.0,
                azimuth: 0.0,
                elevation: 0.0,
                fov: 0.13,
            },
            style,
            VolumeBuffers {
                values: &storage(bytemuck::cast_slice(&values)),
                first: 0,
                cells: &storage(bytemuck::cast_slice(&cells)),
                size: [16; 3],
                spacing: 0.25,
            },
        );
        gpu.queue.submit(Some(encoder.finish()));
        read_rgba8_texture(&gpu, &target, SIZE, SIZE)
            .expect("read the picture")
            .as_chunks()
            .0
            .to_vec()
    }

    #[test]
    fn fog_is_as_thick_as_it_should_be() {
        // White fog of full strength in a cube that is 4 deep.
        let ramp = [[1.0; 3]; RAMP];
        for density in [0.1, 0.5] {
            let style = VolumeStyle {
                scale: Scale::Between(0.0, 1.0),
                ramp: &ramp,
                density,
                sheets: [None; 3],
                looks: &[],
                by_value: false,
                background: [0.0; 3],
            };
            let pixels = draw(&style, |_| 1.0, |_| 0);
            let middle = f32::from(pixels[32 * 65 + 32][0]) / 255.0;
            let expected = 1.0 - libm::expf(-density * 4.0);
            println!("{middle} for {expected}");
            assert!((middle - expected).abs() < 0.03);
            assert_eq!(pixels[0], [0, 0, 0, 255]);
        }
    }

    #[test]
    fn things_hide_what_is_behind_them() {
        let ramp = ramps::heat();
        let looks = [
            Look::default(),
            Look {
                colour: [1.0, 0.0, 0.0],
                cover: 1.0,
            },
        ];
        let mut style = VolumeStyle {
            scale: Scale::Between(0.0, 1.0),
            ramp: &ramp,
            density: 0.0,
            sheets: [None, None, Some(1.0)],
            looks: &looks,
            by_value: false,
            background: [0.0, 0.0, 1.0],
        };
        // A ball in front of a sheet. The camera looks along -z.
        let ball = |at: Vec3| u32::from(at.distance(Vec3::new(2.0, 2.0, 3.0)) < 0.8);
        let pixels = draw(&style, |_| 1.0, ball);
        let at = |x: usize, y: usize| pixels[y * 65 + x];
        let ball_is_red = |p: [u8; 4]| p[0] > 60 && p[1] < 40 && p[2] < 40;
        assert!(ball_is_red(at(32, 32)), "{:?}", at(32, 32));
        // It is lit from above.
        assert!(at(32, 24)[0] > at(32, 40)[0] + 20);
        // The sheet has the colour of its values, and doesn't hide all that is behind it.
        let [r, g, b] = ramp[RAMP - 1].map(|c| (c * 0.94 * 255.0) as u8);
        let got = at(10, 10);
        assert!(got[0].abs_diff(r) < 4 && got[1].abs_diff(g) < 4, "{got:?}");
        assert!(got[2] > b, "{got:?}");
        // The edge of the picture is the background, a bit brighter on top.
        assert!(at(0, 32)[2] == 255 && at(0, 32)[0] == 0);
        // Now it has the colour of the value in it.
        style.by_value = true;
        let pixels = draw(&style, |_| 1.0, ball);
        assert!(pixels[32 * 65 + 32][1] > 90);
    }
}
