//! Beams of light, packets that travel along them, and flashes. They are added to a picture of
//! solid things, which hide what is behind them.

use bytemuck::{Pod, Zeroable};
use ferron_core::glam::Vec3;
use ferron_gpu::GpuContext;
use wgpu::util::DeviceExt as _;

use crate::camera::{Camera, DEPTH, Picture};
use crate::fields::{bound, written};
use crate::solids::{Batch, Solid, Vertex};

/// `Beam` in `beams.wgsl`: a straight beam, or a flash if it ends where it starts.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Beam {
    /// Where it starts.
    pub from: [f32; 3],
    /// How wide it is: one standard deviation of its light across.
    pub wide: f32,
    /// Where it ends.
    pub to: [f32; 3],
    /// How bright its middle is.
    pub strong: f32,
    /// Linear sRGB.
    pub colour: [f32; 3],
    /// How long a short packet on it is, as one standard deviation. 0 for a beam that is always on.
    pub long: f32,
    /// How far the middle of the packet is from the start. It can be outside.
    pub gone: f32,
    /// Not used.
    pub _pad: [f32; 3],
}

/// `Scene` in `beams.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    camera: [[f32; 4]; 4],
    eye: [f32; 3],
    table: f32,
}

const _: () = assert!(size_of::<Beam>() == 64);
const _: () = assert!(size_of::<Uniform>() == 80);

/// Draws beams over solid things.
pub struct BeamRenderer {
    solids: wgpu::RenderPipeline,
    beams: wgpu::RenderPipeline,
    table: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    depth: Option<wgpu::Texture>,
}

impl BeamRenderer {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let shader = gpu
            .device
            .create_shader_module(wgpu::include_wgsl!("shaders/beams.wgsl"));
        let vertex = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];
        let solid = wgpu::vertex_attr_array![
            4 => Float32x3, 5 => Float32, 6 => Float32x4, 7 => Float32x3
        ];
        let buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &vertex,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<Solid>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &solid,
            }),
        ];
        let add = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let targets = [Some(wgpu::ColorTargetState {
            format,
            blend: Some(wgpu::BlendState {
                color: add,
                alpha: add,
            }),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let pipeline = |corner: &str, fill: Option<&str>, buffers: &[_]| {
            gpu.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(corner),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(corner),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers,
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: if fill.is_some() {
                            wgpu::PrimitiveTopology::TriangleStrip
                        } else {
                            wgpu::PrimitiveTopology::TriangleList
                        },
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH,
                        depth_write_enabled: Some(fill.is_none()),
                        depth_compare: Some(wgpu::CompareFunction::Greater),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    fragment: fill.map(|fill| wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(fill),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &targets,
                    }),
                    multiview_mask: None,
                    cache: None,
                })
        };
        Self {
            solids: pipeline("solid", None, &buffers),
            beams: pipeline("beam_corner", Some("fill_beam"), &[]),
            table: pipeline("table_corner", Some("fill_table"), &[]),
            uniform: written(
                gpu,
                "beams",
                size_of::<Uniform>(),
                wgpu::BufferUsages::UNIFORM,
            ),
            depth: None,
        }
    }

    /// Add beams to a picture. `batches` are the solid things on it, and `table` is the height of
    /// a table that shines a little in their light.
    #[expect(clippy::too_many_arguments, reason = "each says something else")]
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        camera: &Camera,
        table: Option<f32>,
        batches: &[Batch<'_>],
        beams: &[Beam],
    ) {
        if beams.is_empty() {
            return;
        }
        let Picture {
            view,
            width,
            height,
        } = target;
        let seen = camera.view();
        let uniform = Uniform {
            camera: (camera.projection(width as f32 / height as f32) * seen).to_cols_array_2d(),
            eye: seen.inverse().transform_point3(Vec3::ZERO).to_array(),
            table: table.unwrap_or_default(),
        };
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        if self
            .depth
            .as_ref()
            .is_some_and(|old| (old.width(), old.height()) != (width, height))
        {
            self.depth = None;
        }
        let depth = self
            .depth
            .get_or_insert_with(|| {
                gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("beams-depth"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: DEPTH,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let upload = |label, contents, usage| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage,
                })
        };
        let solids: Vec<Solid> = batches.iter().flat_map(|b| b.solids).copied().collect();
        let lights = upload(
            "beams",
            bytemuck::cast_slice(beams),
            wgpu::BufferUsages::STORAGE,
        );
        let depth = |load, store| wgpu::RenderPassDepthStencilAttachment {
            view: &depth,
            depth_ops: Some(wgpu::Operations { load, store }),
            stencil_ops: None,
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("beams-depth"),
            depth_stencil_attachment: Some(depth(wgpu::LoadOp::Clear(0.0), wgpu::StoreOp::Store)),
            ..wgpu::RenderPassDescriptor::default()
        });
        if !solids.is_empty() {
            let solids = upload(
                "beams-solids",
                bytemuck::cast_slice(&solids),
                wgpu::BufferUsages::VERTEX,
            );
            let layout = self.solids.get_bind_group_layout(0);
            pass.set_pipeline(&self.solids);
            pass.set_bind_group(
                0,
                &bound(gpu, "solids", &layout, &[(0, &self.uniform)]),
                &[],
            );
            let mut first = 0;
            for batch in batches {
                let last = first + batch.solids.len() as u32;
                if last > first && batch.shape.indices > 0 {
                    pass.set_vertex_buffer(0, batch.shape.vertices.slice(..));
                    pass.set_vertex_buffer(1, solids.slice(..));
                    let triangles = batch.shape.triangles.slice(..);
                    pass.set_index_buffer(triangles, wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..batch.shape.indices, 0, first..last);
                }
                first = last;
            }
        }
        drop(pass);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("beams"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(depth(wgpu::LoadOp::Load, wgpu::StoreOp::Discard)),
            ..wgpu::RenderPassDescriptor::default()
        });
        for (pipeline, shown) in [(&self.table, table.is_some()), (&self.beams, true)] {
            if shown {
                let layout = pipeline.get_bind_group_layout(0);
                let group = bound(gpu, "beams", &layout, &[(0, &self.uniform), (1, &lights)]);
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.draw(0..4, 0..beams.len() as u32);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use ferron_gpu::read_rgba8_texture;

    use super::*;
    use crate::solids::{Mesh, Shape, SolidRenderer, SolidStyle};

    const SIZE: u32 = 64;

    /// Beams in front of a dark room with one box, from the front.
    fn draw(beams: &[Beam], table: Option<f32>, elevation: f32) -> Vec<[u8; 4]> {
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
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        let picture = Picture {
            view: &view,
            width: SIZE,
            height: SIZE,
        };
        let camera = Camera::Orbit {
            target: Vec3::ZERO,
            distance: 60.0,
            azimuth: 0.0,
            elevation,
            fov: 0.15,
        };
        let shape = Shape::new(&gpu, &Mesh::cuboid());
        let solids = [Solid {
            position: [2.5, 0.0, 0.0],
            radius: 0.0,
            rotation: [0.0, 0.0, 0.0, 1.0],
            half: [0.5, 1.0, 0.5],
            border: 0.0,
            colour: [0.0, 0.1, 0.0],
            _pad: 0.0,
        }];
        let batches = [Batch {
            shape: &shape,
            solids: &solids,
        }];
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        SolidRenderer::new(&gpu, target.format()).encode(
            &gpu,
            &mut encoder,
            picture,
            &camera,
            &SolidStyle {
                background: [0.0; 3],
                floor: None,
                stage: (Vec3::ZERO, 6.0),
            },
            &batches,
        );
        BeamRenderer::new(&gpu, target.format()).encode(
            &gpu,
            &mut encoder,
            picture,
            &camera,
            table,
            &batches,
            beams,
        );
        gpu.queue.submit(Some(encoder.finish()));
        read_rgba8_texture(&gpu, &target, SIZE, SIZE)
            .expect("read the picture")
            .as_chunks()
            .0
            .to_vec()
    }

    /// 64 pixels show 9 units.
    fn red(pixels: &[[u8; 4]], x: f32, y: f32) -> u8 {
        let [column, row] = [x, -y].map(|at| ((at / 9.0 + 0.5) * 64.0) as usize);
        pixels[row * 64 + column][0]
    }

    const BEAM: Beam = Beam {
        from: [-3.0, 0.0, 0.0],
        wide: 0.2,
        to: [4.0, 0.0, 0.0],
        strong: 0.5,
        colour: [1.0, 0.0, 0.0],
        long: 0.0,
        gone: 0.0,
        _pad: [0.0; 3],
    };

    #[test]
    fn beams_shine_where_nothing_hides_them() {
        let pixels = draw(&[BEAM], None, 0.0);
        assert!(red(&pixels, 0.0, 0.0) > 100 && red(&pixels, 3.7, 0.0) > 100);
        // Above it, left of its start, and behind the box there is nothing.
        assert!(red(&pixels, 0.0, 1.5) == 0 && red(&pixels, -3.5, 0.0) == 0);
        assert!(red(&pixels, 2.5, 0.0) == 0);
        let front = Beam {
            from: [-3.0, 0.0, 2.0],
            to: [4.0, 0.0, 2.0],
            ..BEAM
        };
        assert!(red(&draw(&[front], None, 0.0), 2.5, 0.0) > 100);
    }

    #[test]
    fn a_packet_is_where_it_got_to() {
        let packet = Beam {
            long: 0.5,
            gone: 2.0,
            ..BEAM
        };
        let pixels = draw(&[packet], None, 0.0);
        let [before, there, behind] = [-3.0, -1.0, 1.0].map(|x| red(&pixels, x, 0.0));
        assert!(
            there > 100 && before < 5 && behind < 5,
            "{before} {there} {behind}"
        );
    }

    #[test]
    fn a_flash_is_round_and_the_table_shines() {
        let flash = Beam {
            from: [-1.0, 1.0, 0.0],
            to: [-1.0, 1.0, 0.0],
            ..BEAM
        };
        let pixels = draw(&[flash], None, 0.0);
        let around = [(0.2, 0.0), (-0.2, 0.0), (0.0, 0.2), (0.0, -0.2)];
        let around = around.map(|(x, y)| red(&pixels, -1.0 + x, 1.0 + y));
        assert!(red(&pixels, -1.0, 1.0) > 100 && around.iter().all(|red| *red > 40));
        // From above, there is light next to a beam only if there is a table.
        let high = Beam {
            from: [-3.0, 1.0, 0.0],
            to: [4.0, 1.0, 0.0],
            strong: 1.0,
            ..BEAM
        };
        let [without, with] = [None, Some(0.0)].map(|table| draw(&[high], table, 1.57));
        assert!(red(&without, 0.0, 1.3) == 0 && red(&with, 0.0, 1.3) > 2);
    }
}
