//! Drawing water straight from GPU buffers: as a block with waves on it, or a canal from the side.

use bytemuck::{Pod, Zeroable};
use ferron_core::glam::Vec3;
use ferron_gpu::GpuContext;

use crate::camera::{Camera, DEPTH, Picture, SAMPLES, Samples};
use crate::fields::{bound, cover, covering, raw_ramp, written};
use crate::ramps::{RAMP, Ramp};

/// Most triangles that can float on the water.
pub const FACETS: usize = 4096;

/// A triangle of something that floats. `Facet` in `water.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Facet {
    /// Its corners in the picture, where heights are [`WaterStyle::tall`]. The fourth number
    /// doesn't count.
    pub corners: [[f32; 4]; 3],
    /// Linear sRGB. The fourth number doesn't count.
    pub colour: [f32; 4],
}

const _: () = assert!(size_of::<Facet>() == 64);

/// How water looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterStyle {
    /// Linear sRGB colour of a lot of it.
    pub body: [f32; 3],
    /// How quickly it takes away red, green and blue, for each unit of length.
    pub murky: [f32; 3],
    /// How many times as tall as they are waves and ground are drawn.
    pub tall: f32,
    /// Where the block ends below.
    pub base: f32,
    /// How steep the surface gets before it turns white, or 0 if it never does. This is just for
    /// looks.
    pub foam: f32,
    /// How high a wave is that stands out.
    pub swell: f32,
    /// How far above a level of 0 sand reaches. Then there is grass, and far above that rock.
    pub shore: f32,
}

/// Where the water is.
#[derive(Clone, Copy, Debug)]
pub struct WaterBuffers<'a> {
    /// How high the surface is: one `f32` for each cell, with neighbours along x next to each
    /// other.
    pub levels: &'a wgpu::Buffer,
    /// How high the ground is, in the same order. Without it there is water all the way down.
    pub ground: Option<&'a wgpu::Buffer>,
    /// How many cells there are along x and z. The first one starts at 0.
    pub size: [u32; 2],
    /// How wide a cell is.
    pub spacing: f32,
    /// Water that is less deep doesn't show.
    pub dry: f32,
}

/// `Water` in `water.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    to_picture: [[f32; 4]; 4],
    eye: [f32; 3],
    spacing: f32,
    size: [u32; 2],
    /// In pixels.
    height: f32,
    has_ground: u32,
    base: f32,
    dry: f32,
    tall: f32,
    foam: f32,
    murky: [f32; 3],
    shore: f32,
    body: [f32; 3],
    swell: f32,
}

const _: () = assert!(size_of::<Uniform>() == 144);

/// Draws a block of water in space.
pub struct WaterRenderer {
    layout: wgpu::BindGroupLayout,
    sky: wgpu::RenderPipeline,
    ground: wgpu::RenderPipeline,
    sides: wgpu::RenderPipeline,
    facets: wgpu::RenderPipeline,
    surface: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    things: wgpu::Buffer,
    /// Bound where there is no ground.
    nothing: wgpu::Buffer,
    format: wgpu::TextureFormat,
    samples: Samples,
}

impl WaterRenderer {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/water.wgsl").into()),
        });
        let entries: [_; 4] = std::array::from_fn(|i| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: if i == 0 {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage { read_only: true }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water"),
            entries: &entries,
        });
        let pipelines = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |corner: &str, fill: &str, topology| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(corner),
                layout: Some(&pipelines),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(corner),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: SAMPLES,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fill),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(format.into())],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let list = wgpu::PrimitiveTopology::TriangleList;
        let strip = wgpu::PrimitiveTopology::TriangleStrip;
        let storage = wgpu::BufferUsages::STORAGE;
        Self {
            sky: pipeline("sky_corner", "fill_sky", list),
            ground: pipeline("ground_corner", "fill_ground", strip),
            sides: pipeline("side_corner", "fill_side", strip),
            facets: pipeline("facet_corner", "fill_facet", list),
            surface: pipeline("surface_corner", "fill_surface", strip),
            uniform: written(
                gpu,
                "water",
                size_of::<Uniform>(),
                wgpu::BufferUsages::UNIFORM,
            ),
            things: written(gpu, "facets", FACETS * size_of::<Facet>(), storage),
            nothing: written(gpu, "no-ground", 4, storage),
            layout,
            format,
            samples: Samples::default(),
        }
    }

    /// Record a picture of water, and of the first [`FACETS`] triangles of what floats on it. The
    /// camera has to be one in space.
    #[expect(clippy::too_many_arguments, reason = "none of them belong together")]
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        camera: &Camera,
        style: &WaterStyle,
        water: WaterBuffers<'_>,
        facets: &[Facet],
    ) {
        let view = camera.view();
        let to_picture = camera.projection(target.width as f32 / target.height as f32) * view;
        let uniform = Uniform {
            to_picture: to_picture.to_cols_array_2d(),
            eye: view.inverse().transform_point3(Vec3::ZERO).to_array(),
            spacing: water.spacing,
            size: water.size,
            height: target.height as f32,
            has_ground: u32::from(water.ground.is_some()),
            base: style.base,
            dry: water.dry,
            tall: style.tall,
            foam: style.foam,
            murky: style.murky,
            shore: style.shore,
            body: style.body,
            swell: style.swell,
        };
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        let facets = &facets[..facets.len().min(FACETS)];
        gpu.record_write(encoder, &self.things, facets);
        let buffers = [
            (0, &self.uniform),
            (1, water.levels),
            (2, water.ground.unwrap_or(&self.nothing)),
            (3, &self.things),
        ];
        let group = bound(gpu, "water", &self.layout, &buffers);
        let [colour, depth] = self
            .samples
            .views(gpu, self.format, target.width, target.height);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("water"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &colour,
                depth_slice: None,
                resolve_target: Some(target.view),
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Discard,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &group, &[]);
        let [wide, deep] = water.size;
        pass.set_pipeline(&self.sky);
        pass.draw(0..3, 0..1);
        if water.ground.is_some() {
            pass.set_pipeline(&self.ground);
            pass.draw(0..2 * wide, 0..deep - 1);
        }
        if !facets.is_empty() {
            pass.set_pipeline(&self.facets);
            pass.draw(0..3 * facets.len() as u32, 0..1);
        }
        pass.set_pipeline(&self.sides);
        pass.draw(0..2 * wide.max(deep), 0..8);
        pass.set_pipeline(&self.surface);
        pass.draw(0..2 * wide, 0..deep - 1);
    }
}

/// How a canal looks from the side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanalStyle<'a> {
    /// Linear sRGB colour of the water.
    pub water: [f32; 3],
    /// How many times as tall as they are waves and ground are drawn.
    pub tall: f32,
    /// How fast water has to flow to look strong in the colours of `ramp`, or 0 for one colour.
    pub fast: f32,
    /// Colours for water that flows down x, up to those for water that flows up x.
    pub ramp: &'a Ramp,
}

/// Where the water of a canal is.
#[derive(Clone, Copy, Debug)]
pub struct CanalBuffers<'a> {
    /// How high the surface is, one `f32` for each cell. If [`CanalStyle::fast`] isn't 0, then how
    /// much flows through each cell, which is the speed times the depth.
    pub levels: &'a wgpu::Buffer,
    /// How high the ground is.
    pub ground: &'a wgpu::Buffer,
    /// How many cells there are. The first one starts at 0.
    pub cells: u32,
    /// How wide a cell is.
    pub spacing: f32,
    /// Water that is less deep doesn't show.
    pub dry: f32,
}

/// `Canal` in `canal.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CanalUniform {
    centre: [f32; 2],
    half: [f32; 2],
    pixel: f32,
    spacing: f32,
    cells: u32,
    dry: f32,
    fast: f32,
    tall: f32,
    _pad: [f32; 2],
    water: [f32; 4],
}

const _: () = assert!(size_of::<CanalUniform>() == 64);

/// Draws the water of a canal from the side.
pub struct CanalRenderer {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    ramp: wgpu::Buffer,
}

impl CanalRenderer {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        Self {
            pipeline: covering(gpu, "canal", include_str!("shaders/canal.wgsl"), format),
            uniform: written(
                gpu,
                "canal",
                size_of::<CanalUniform>(),
                wgpu::BufferUsages::UNIFORM,
            ),
            ramp: written(gpu, "ramp", RAMP * 16, wgpu::BufferUsages::STORAGE),
        }
    }

    /// Record a picture of a canal. The camera has to be a flat one, for heights as they are drawn.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        camera: &Camera,
        style: &CanalStyle<'_>,
        canal: CanalBuffers<'_>,
    ) {
        let Camera::Flat { centre, height } = *camera else {
            return;
        };
        let pixel = height / target.height as f32;
        let [r, g, b] = style.water;
        let uniform = CanalUniform {
            centre: centre.to_array(),
            half: [0.5 * pixel * target.width as f32, 0.5 * height],
            pixel,
            spacing: canal.spacing,
            cells: canal.cells,
            dry: canal.dry,
            fast: style.fast,
            tall: style.tall,
            _pad: [0.0; 2],
            water: [r, g, b, 1.0],
        };
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        gpu.record_write(encoder, &self.ramp, &raw_ramp(style.ramp));
        let buffers = [
            (0, &self.uniform),
            (1, canal.levels),
            (2, canal.ground),
            (3, &self.ramp),
        ];
        let layout = self.pipeline.get_bind_group_layout(0);
        let group = bound(gpu, "canal", &layout, &buffers);
        cover(encoder, "canal", target.view, &self.pipeline, &group);
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::glam::Vec2;
    use ferron_gpu::read_rgba8_texture;
    use wgpu::util::DeviceExt as _;

    use super::*;
    use crate::ramps;

    const SIZE: u32 = 64;

    fn storage(gpu: &GpuContext, values: &[f32]) -> wgpu::Buffer {
        gpu.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(values),
                usage: wgpu::BufferUsages::STORAGE,
            })
    }

    fn draw(
        record: impl FnOnce(&GpuContext, &mut wgpu::CommandEncoder, Picture<'_>),
    ) -> Vec<[u8; 4]> {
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
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let picture = Picture {
            view: &target.create_view(&Default::default()),
            width: SIZE,
            height: SIZE,
        };
        record(&gpu, &mut encoder, picture);
        gpu.queue.submit(Some(encoder.finish()));
        read_rgba8_texture(&gpu, &target, SIZE, SIZE)
            .expect("read the picture")
            .as_chunks()
            .0
            .to_vec()
    }

    #[test]
    fn canals_show_water_between_ground_and_sky() {
        // 8 cells of 1 with ground at 1 and water up to 3, and land on the right side.
        let ground = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 6.0, 6.0];
        let levels: Vec<f32> = ground.iter().map(|b: &f32| b.max(3.0)).collect();
        let pixels = draw(|gpu, encoder, picture| {
            CanalRenderer::new(gpu, wgpu::TextureFormat::Rgba8Unorm).encode(
                gpu,
                encoder,
                picture,
                &Camera::Flat {
                    centre: Vec2::splat(4.0),
                    height: 8.0,
                },
                &CanalStyle {
                    water: [0.0, 0.2, 0.9],
                    tall: 1.0,
                    fast: 0.0,
                    ramp: &ramps::sound(),
                },
                CanalBuffers {
                    levels: &storage(gpu, &levels),
                    ground: &storage(gpu, &ground),
                    cells: 8,
                    spacing: 1.0,
                    dry: 1e-3,
                },
            );
        });
        // 8 pixels for each unit, from the top.
        let at = |x: f32, y: f32| pixels[((8.0 - y) * 8.0) as usize * 64 + (x * 8.0) as usize];
        let is_water = |p: [u8; 4]| p[2] > 2 * p[0] && p[2] > 60;
        assert!(is_water(at(2.0, 2.0)) && is_water(at(4.0, 1.3)));
        assert!(!is_water(at(2.0, 3.4)) && !is_water(at(2.0, 0.7)) && !is_water(at(7.0, 2.0)));
        let soil = at(7.0, 3.0);
        assert!(soil[0] > soil[2], "{soil:?}");
    }

    #[test]
    fn water_hides_what_is_far_below() {
        let level = 1.0;
        // Ground that rises out of the water towards x.
        let ground: Vec<f32> = (0..256).map(|i| (i % 16) as f32 * 0.25 - 2.0).collect();
        let levels: Vec<f32> = ground.iter().map(|b| b.max(level)).collect();
        let boat = Facet {
            corners: [
                [1.0, 1.6, 7.0, 0.0],
                [3.0, 1.6, 7.0, 0.0],
                [2.0, 1.6, 9.0, 0.0],
            ],
            colour: [1.0, 0.0, 0.0, 0.0],
        };
        let pixels = draw(|gpu, encoder, picture| {
            WaterRenderer::new(gpu, wgpu::TextureFormat::Rgba8Unorm).encode(
                gpu,
                encoder,
                picture,
                // From straight above, x to the right and z down.
                &Camera::Orbit {
                    target: Vec3::new(8.0, 1.0, 8.0),
                    distance: 60.0,
                    azimuth: 0.0,
                    elevation: std::f32::consts::FRAC_PI_2,
                    fov: 0.2655,
                },
                &WaterStyle {
                    body: [0.0, 0.05, 0.4],
                    murky: [1.0, 0.8, 0.6],
                    tall: 1.0,
                    base: -3.0,
                    foam: 0.0,
                    swell: 1.0,
                    shore: 1.0,
                },
                WaterBuffers {
                    levels: &storage(gpu, &levels),
                    ground: Some(&storage(gpu, &ground)),
                    size: [16; 2],
                    spacing: 1.0,
                    dry: 1e-3,
                },
                &[boat],
            );
        });
        // 4 pixels for each unit.
        let at = |x: usize, z: usize| pixels[(z * 4 + 2) * 64 + x * 4 + 2];
        let [deep, low, land] = [at(4, 4), at(11, 4), at(14, 4)];
        println!("{deep:?} {low:?} {land:?}");
        assert!(deep[2] > 2 * deep[0], "{deep:?}");
        // The ground shows through where the water is less deep, and is dry above it.
        assert!(low[0] > deep[0] + 10 && land[1] > 2 * land[2]);
        let boat = at(2, 7);
        assert!(boat[0] > 100 && boat[1] < 30, "{boat:?}");
    }
}
