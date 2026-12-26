//! Numbers in space that shine from within, like what a scanner finds of a tracer: the more, the hotter
//! and the harder to look through.

use bytemuck::{Pod, Zeroable};
use ferron_core::glam::{Mat4, Vec3};
use ferron_gpu::{GpuContext, wgpu};

use crate::camera::{Camera, Picture};
use crate::fields::written;
use crate::scans::Cut;

/// How they look.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TracerStyle {
    /// The number that is as hot as can be.
    pub most: f32,
    /// How much a unit of length hides there: the share that comes through is e to the minus this.
    pub dense: f32,
    pub bright: f32,
    pub cut: Option<Cut>,
}

/// `Load` in `scan_load.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Load {
    size: [u32; 3],
    _pad: u32,
}

/// `Tracers` in `tracers.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    back: [[f32; 4]; 4],
    eye: [f32; 3],
    cell: f32,
    half: [f32; 3],
    most: f32,
    light: [f32; 3],
    cut_axis: u32,
    cut_at: f32,
    cut_side: f32,
    dense: f32,
    bright: f32,
    picture: [f32; 2],
    _pad: [f32; 2],
}

const _: () = assert!(size_of::<Uniform>() == 144);

/// Draws them over a picture.
pub struct TracerRenderer {
    copy: wgpu::ComputePipeline,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    load: wgpu::Buffer,
    uniform: wgpu::Buffer,
    /// The slope and the value in each cell, made again if the size changes.
    texture: Option<wgpu::Texture>,
}

impl TracerRenderer {
    /// Prepare to draw to textures of `format`, as light that isn't toned yet.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let source = concat!(
            include_str!("shaders/hot.wgsl"),
            include_str!("shaders/tracers.wgsl")
        );
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("tracers"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipeline = gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("tracers"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("corner"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fill"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
        let uniform = wgpu::BufferUsages::UNIFORM;
        Self {
            copy: gpu.compute_pipeline(include_str!("shaders/scan_load.wgsl"), "copy"),
            pipeline,
            sampler: gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("tracers"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            load: written(gpu, "tracers-load", size_of::<Load>(), uniform),
            uniform: written(gpu, "tracers", size_of::<Uniform>(), uniform),
            texture: None,
        }
    }

    /// Record the numbers that the next pictures show.
    pub fn load(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        values: &wgpu::Buffer,
        cells: [u32; 3],
    ) {
        let extent = wgpu::Extent3d {
            width: cells[0],
            height: cells[1],
            depth_or_array_layers: cells[2],
        };
        self.texture.take_if(|texture| texture.size() != extent);
        let view = self
            .texture
            .get_or_insert_with(|| {
                gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("tracers"),
                    size: extent,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        gpu.record_write(
            encoder,
            &self.load,
            &[Load {
                size: cells,
                _pad: 0,
            }],
        );
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tracers-load"),
            layout: &self.copy.get_bind_group_layout(0),
            entries: &[
                entry(0, self.load.as_entire_binding()),
                entry(1, values.as_entire_binding()),
                entry(2, wgpu::BindingResource::TextureView(&view)),
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("tracers-load"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.copy);
        pass.set_bind_group(0, &group, &[]);
        let [x, y, z] = cells.map(|cells| cells.div_ceil(4));
        pass.dispatch_workgroups(x, y, z);
    }

    /// Record what [`load`](Self::load) got last, over what `target` has. Nothing happens without that.
    /// `place` goes from the cells, whose middle is at 0, to the world of the camera, which has to be one
    /// in space. A cell is `cell` wide.
    pub fn encode(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        (camera, place): (&Camera, Mat4),
        cell: f32,
        style: &TracerStyle,
    ) {
        let Some(texture) = &self.texture else {
            return;
        };
        let to_view = camera.view() * place;
        let projection = camera.projection(target.width as f32 / target.height as f32);
        let up = place.inverse().transform_vector3(Vec3::Y).normalize();
        let back = to_view.inverse();
        // Light comes from above and from the left of the eye.
        let side = back.transform_vector3(Vec3::new(-0.6, 0.0, 0.8));
        let size = texture.size();
        let uniform = Uniform {
            back: (projection * to_view).inverse().to_cols_array_2d(),
            eye: back.transform_point3(Vec3::ZERO).to_array(),
            cell,
            half: [size.width, size.height, size.depth_or_array_layers]
                .map(|cells| 0.5 * cells as f32 * cell),
            most: style.most.max(1e-30),
            light: (side.normalize() * 0.8 + up * 0.8).normalize().to_array(),
            cut_axis: style.cut.map_or(3, |cut| cut.axis as u32),
            cut_at: style.cut.map_or(0.0, |cut| cut.at),
            cut_side: style
                .cut
                .map_or(1.0, |cut| if cut.above { 1.0 } else { -1.0 }),
            dense: style.dense,
            bright: style.bright,
            picture: [target.width as f32, target.height as f32],
            _pad: [0.0; 2],
        };
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tracers"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, self.uniform.as_entire_binding()),
                entry(1, wgpu::BindingResource::TextureView(&view)),
                entry(2, wgpu::BindingResource::Sampler(&self.sampler)),
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tracers"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use ferron_gpu::read_rgba8_texture;
    use wgpu::util::DeviceExt as _;

    use super::*;

    const CELLS: usize = 32;
    const SIZE: u32 = 65;

    /// The middle, and a place beside it: a ball of 1 with a radius of 5 in one of 0.3 with a radius of 12,
    /// over blue.
    fn seen(cut: Option<Cut>, dense: f32) -> [[u8; 4]; 3] {
        let gpu = GpuContext::new_headless(true).unwrap();
        let values: Vec<f32> = (0..CELLS * CELLS * CELLS)
            .map(|i| {
                let at = [i % CELLS, i / CELLS % CELLS, i / CELLS / CELLS];
                let far = Vec3::from(at.map(|v| v as f32 - 15.5)).length();
                match far {
                    far if far < 5.0 => 2.0,
                    far if far < 12.0 => 0.6,
                    _ => 0.0,
                }
            })
            .collect();
        let values = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&values),
                usage: wgpu::BufferUsages::STORAGE,
            });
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
        let view = target.create_view(&Default::default());
        // It looks along -z of the cells.
        let camera = Camera::Orbit {
            target: Vec3::ZERO,
            distance: 100.0,
            azimuth: 0.0,
            elevation: 0.0,
            fov: 0.35,
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLUE),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        let mut renderer = TracerRenderer::new(&gpu, target.format());
        renderer.load(&gpu, &mut encoder, &values, [CELLS as u32; 3]);
        renderer.encode(
            &gpu,
            &mut encoder,
            Picture {
                view: &view,
                width: SIZE,
                height: SIZE,
            },
            (&camera, Mat4::IDENTITY),
            1.0,
            &TracerStyle {
                most: 2.0,
                dense,
                bright: 1.0,
                cut,
            },
        );
        gpu.queue.submit(Some(encoder.finish()));
        let picture = read_rgba8_texture(&gpu, &target, SIZE, SIZE).unwrap();
        let pixels = picture.as_chunks::<4>().0;
        [0, 16, 31].map(|x| pixels[32 * SIZE as usize + 32 + x])
    }

    #[test]
    fn hot_things_shine_and_hide_what_is_behind() {
        let [middle, side, nothing] = seen(None, 1.0);
        assert_eq!(nothing, [0, 0, 255, 255]);
        // Red comes before green.
        assert!(middle[0] > 120 && middle[1] > 60, "{middle:?}");
        assert!(side[0] > side[1] && middle[0] > side[0], "{side:?}");
        // One that hardly hides anything lets the ground through.
        let [thin, ..] = seen(None, 0.002);
        assert!(thin[2] > 200 && thin[0] < 60, "{thin:?}");
    }

    #[test]
    fn a_cut_shows_how_hot_it_is() {
        // Everything in front of the middle is gone, for one of the four that the eye can be in front of.
        let cuts = [(0, true), (0, false), (2, true), (2, false)].map(|(axis, above)| {
            let cut = Cut {
                axis,
                at: 0.0,
                above,
            };
            seen(Some(cut), 0.002)
        });
        // As hot as can be is nearly white, and a third of it is red.
        let shown = cuts.iter().filter(|[middle, side, _]| {
            middle[0] == 255 && middle[1] > 220 && side[0] > 90 && side[1] < 30 && side[2] < 90
        });
        assert_eq!(shown.count(), 1, "{cuts:?}");
    }
}
