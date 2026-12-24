//! Drawing very many stars whose places are on the GPU.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_core::glam::Mat4;
use ferron_gpu::GpuContext;
use wgpu::util::DeviceExt as _;

use crate::agx::AgxPresentPass;
use crate::camera::{Camera, Picture};

/// Light adds up here before it is turned into the colours of a screen.
const LIGHT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Stars that look alike.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarGroup {
    /// How many there are. They come after those of the group before.
    pub count: u32,
    /// Linear sRGB for the slow, those in between and the fast.
    pub colours: [[f32; 3]; 3],
    /// How fast the slow and the fast are.
    pub speeds: [f32; 2],
    /// How large each looks, in the units of their places. They have no edge, and are never
    /// smaller than a few pixels.
    pub radius: f32,
    /// How bright a surface is that is covered with one star for each unit of area. The picture
    /// is as bright from far away as from nearby. The group is not drawn if this is 0.
    pub light: f32,
}

/// Where the stars are, and how to show them.
#[derive(Clone, Copy, Debug)]
pub struct Stars<'a, D: Dim> {
    /// One `f32` for each axis.
    pub places: &'a wgpu::Buffer,
    /// The same.
    pub velocities: &'a wgpu::Buffer,
    pub groups: &'a [StarGroup],
    /// From their places to those of the picture, where y is up. It has to scale all axes alike.
    pub to_picture: Mat4,
    /// Draw them this much time ahead along their velocities.
    pub ahead: f32,
    /// The rate at which space expands, if it does. Only speed on top of that counts for colours.
    pub flow: f32,
    /// Linear sRGB colour behind everything.
    pub background: [f32; 3],
    /// Everything is this much brighter.
    pub exposure: f32,
    pub dim: std::marker::PhantomData<D>,
}

/// `Stars` in `stars.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    view: [[f32; 4]; 4],
    projection: [[f32; 4]; 4],
    size: [f32; 2],
    scale: f32,
    axes: u32,
    ahead: f32,
    flow: f32,
    _pad: [f32; 2],
}

/// `Group` in `stars.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GroupUniform {
    colours: [[f32; 4]; 3],
    slow: f32,
    fast: f32,
    radius: f32,
    light: f32,
}

const _: () = assert!(size_of::<Uniform>() == 160 && size_of::<GroupUniform>() == 64);

/// Draws stars as spots of light that add up, however many there are.
pub struct StarRenderer {
    pipeline: wgpu::RenderPipeline,
    present: AgxPresentPass,
    light: Option<wgpu::Texture>,
}

impl StarRenderer {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("stars.wgsl"),
                source: wgpu::ShaderSource::Wgsl(include_str!("shaders/stars.wgsl").into()),
            });
        let add = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("stars"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("corner"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("spot"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: LIGHT,
                        blend: Some(wgpu::BlendState {
                            color: add,
                            alpha: add,
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
        Self {
            pipeline,
            present: AgxPresentPass::new(gpu, format),
            light: None,
        }
    }

    /// Record a picture.
    pub fn encode<D: Dim>(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        camera: &Camera,
        stars: &Stars<'_, D>,
    ) {
        let Picture {
            view,
            width,
            height,
        } = target;
        let small = |label, contents: &[u8]| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage: wgpu::BufferUsages::UNIFORM,
                })
        };
        let uniform = small(
            "stars-uniform",
            bytemuck::bytes_of(&Uniform {
                view: (camera.view() * stars.to_picture).to_cols_array_2d(),
                projection: camera
                    .projection(width as f32 / height as f32)
                    .to_cols_array_2d(),
                size: [width as f32, height as f32],
                scale: stars.to_picture.x_axis.length(),
                axes: D::AXES as u32,
                ahead: stars.ahead,
                flow: stars.flow,
                _pad: [0.0; 2],
            }),
        );
        if let Some(light) = &self.light
            && (light.width(), light.height()) != (width, height)
        {
            self.light = None;
        }
        let light = self
            .light
            .get_or_insert_with(|| {
                gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("stars-light"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: LIGHT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let [r, g, b] = stars.background.map(f64::from);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("stars"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &light,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 1.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        let mut first = 0;
        for group in stars.groups {
            let range = first..first + group.count;
            first = range.end;
            if group.light <= 0.0 || range.is_empty() {
                continue;
            }
            let look = small(
                "stars-group",
                bytemuck::bytes_of(&GroupUniform {
                    colours: group.colours.map(|[r, g, b]| [r, g, b, 0.0]),
                    slow: group.speeds[0],
                    // Never the same, or all would be undefined.
                    fast: group.speeds[1].max(group.speeds[0] + f32::MIN_POSITIVE),
                    radius: group.radius,
                    light: group.light,
                }),
            );
            let buffers = [&uniform, stars.places, stars.velocities, &look];
            let entries: Vec<_> = (0..)
                .zip(buffers)
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("stars"),
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..4, range);
        }
        drop(pass);
        let light = self.present.create_bind_group(gpu, &light);
        self.present
            .encode(gpu, encoder, &light, view, stars.exposure, None);
    }
}

#[cfg(test)]
mod tests {
    use std::marker::PhantomData;

    use ferron_core::D2;
    use ferron_core::glam::Vec2;
    use ferron_gpu::read_rgba8_texture;

    use super::*;

    const SIZE: u32 = 64;

    /// The sum of each colour, for stars at the given places with some speed to the right.
    fn draw(places: &[[f32; 2]], speed: f32, height: f32, groups: &[StarGroup]) -> [u32; 3] {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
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
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let buffer = |contents: &[[f32; 2]]| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(contents),
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };
        let velocities = vec![[speed, 0.0]; places.len()];
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        StarRenderer::new(&gpu, target.format()).encode::<D2>(
            &gpu,
            &mut encoder,
            Picture {
                view: &target.create_view(&Default::default()),
                width: SIZE,
                height: SIZE,
            },
            &Camera::Flat {
                centre: Vec2::ZERO,
                height,
            },
            &Stars {
                places: &buffer(places),
                velocities: &buffer(&velocities),
                groups,
                to_picture: Mat4::IDENTITY,
                ahead: 0.0,
                flow: 0.0,
                background: [0.0; 3],
                exposure: 1.0,
                dim: PhantomData,
            },
        );
        gpu.queue.submit(Some(encoder.finish()));
        let pixels = read_rgba8_texture(&gpu, &target, SIZE, SIZE).expect("read the picture");
        let mut sums = [0; 3];
        for pixel in pixels.as_chunks::<4>().0 {
            for (sum, part) in sums.iter_mut().zip(pixel) {
                *sum += u32::from(*part);
            }
        }
        sums
    }

    fn group(count: u32, colour: [f32; 3], radius: f32, light: f32) -> StarGroup {
        StarGroup {
            count,
            colours: [colour; 3],
            speeds: [0.0, 1.0],
            radius,
            light,
        }
    }

    #[test]
    fn groups_have_their_own_colours() {
        let red = group(1, [1.0, 0.0, 0.0], 1.0, 2.0);
        let blue = group(1, [0.0, 0.0, 1.0], 1.0, 2.0);
        let places = [[-2.0, 0.0], [2.0, 0.0]];
        let all = draw(&places, 0.0, 8.0, &[red, blue]);
        let dark = StarGroup { light: 0.0, ..red };
        let one = draw(&places, 0.0, 8.0, &[dark, blue]);
        assert!(all[0] > 2 * one[0], "{all:?} {one:?}");
        assert!(one[2] > 2 * one[0], "{one:?}");
        // In the corner, nothing is drawn.
        assert_eq!(draw(&[[100.0, 0.0]], 0.0, 8.0, &[red]), [0; 3]);
    }

    #[test]
    fn speed_changes_the_colour() {
        let mut look = group(1, [0.0; 3], 1.0, 2.0);
        look.colours = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for (speed, strongest) in [(0.0, 0), (0.5, 1), (1.0, 2), (9.0, 2)] {
            let sums = draw(&[[0.0, 0.0]], speed, 8.0, &[look]);
            let most = (0..3).max_by_key(|&i| sums[i]);
            assert_eq!(most, Some(strongest), "{speed}: {sums:?}");
        }
    }

    #[test]
    fn a_picture_is_as_bright_from_far_away() {
        // An even square of stars that covers the picture both times.
        let places: Vec<[f32; 2]> = (0..200)
            .flat_map(|x| (0..200).map(move |y| [x as f32 * 0.2 - 20.0, y as f32 * 0.2 - 20.0]))
            .collect();
        let look = group(40_000, [1.0; 3], 0.5, 0.008);
        let (near, far) = (
            draw(&places, 0.0, 8.0, &[look]),
            draw(&places, 0.0, 32.0, &[look]),
        );
        let ratio = far[0] as f32 / near[0] as f32;
        assert!((0.95..1.05).contains(&ratio), "{near:?} {far:?}");
        assert!(near[0] > 64 * 64 * 60);
    }
}
