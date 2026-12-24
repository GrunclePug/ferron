//! Drawing sand, snow, mud, jelly and water from the grains of a simulation, together with solid
//! things and glass. In 2D matter has a smooth outline. In 3D it has a surface that is smoothed as
//! much as each material asks for, is lit like the things in [`solids`](crate::solids), and shades
//! them and is shaded by them.

use std::marker::PhantomData;

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_core::glam::Vec3;
use ferron_core::glam::camera::rh::proj::directx;
use ferron_core::glam::camera::rh::view::look_at_mat4;
use ferron_gpu::{GpuContext, prelude};
use wgpu::util::DeviceExt as _;

use crate::camera::{Camera, DEPTH, Picture};
use crate::solids::{Batch, LIGHT, Solid, Vertex};

/// Materials in a [`MatterStyle`].
pub const LOOKS: usize = 16;

/// Pixels along each side of the shadow map.
const SHADOWS: u32 = 2048;

/// Most pixels to draw for a picture that is made smaller afterwards. It takes about 40 bytes for
/// each of them.
const MOST_PIXELS: u32 = 16_000_000;

/// What the light of a scene is kept in.
const LIGHT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// How far away the nearest grain is.
const FAR: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// The colour and material of the nearest grain.
const TINT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// How much matter is behind a pixel.
const THICKNESS: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;

/// What a material looks like. `Look` in `matter.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Look {
    /// Linear sRGB. For clear matter, what is left of white light after it went through a layer
    /// as thick as `clear`.
    pub colour: [f32; 3],
    /// How much brighter or darker single grains are: 0 for none, 0.3 for sand.
    pub grainy: f32,
    /// How far the surface is smoothed, in radii of a grain. 0 shows every grain, 6 none. In 2D,
    /// 1 or more mixes the colours of neighbours.
    pub soft: f32,
    /// How bright reflections are, from 0 to 1.
    pub gloss: f32,
    /// How deep one can look into it, in the units of the world. 0 if it is opaque.
    pub clear: f32,
    /// How much of the light a deep layer of clear matter sends back in its own colour instead of
    /// letting it through: 0 for clean water, 1 for milk. It casts a shadow from 0.3 on.
    pub milky: f32,
}

impl Look {
    /// Opaque and dull.
    pub const PLAIN: Self = Self {
        colour: [0.5; 3],
        grainy: 0.0,
        soft: 0.0,
        gloss: 0.0,
        clear: 0.0,
        milky: 0.0,
    };
}

/// What a scene looks like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatterStyle {
    /// Half the distance between grains at rest.
    pub radius: f32,
    /// For each material.
    pub looks: [Look; LOOKS],
    /// Show how fast grains are instead of their colours, from dark blue for those at rest to
    /// light yellow for those with this speed.
    pub top_speed: Option<f32>,
    /// Linear sRGB colour behind everything.
    pub background: [f32; 3],
    /// Height of a floor that goes on into the distance. 3D only.
    pub floor: Option<f32>,
    /// How far the lines on the floor are apart.
    pub lines: f32,
    /// The middle of what casts shadows, and how far it reaches. 3D only.
    pub stage: (Vec3, f32),
}

/// The grains to draw, as the simulation has them.
#[derive(Clone, Copy, Debug)]
pub struct MatterBuffers<'a> {
    /// `D::AXES` packed `f32` for each grain.
    pub positions: &'a wgpu::Buffer,
    /// As packed as the positions.
    pub velocities: &'a wgpu::Buffer,
    /// One `u32` for each grain: which of the looks it has in the lowest 4 bits, and its number
    /// from the 8th bit on.
    pub labels: &'a wgpu::Buffer,
    /// One `u32` for each number: a colour of its own from [`own_colour`], or 0 for the colour of
    /// its material.
    pub colours: &'a wgpu::Buffer,
    /// How many grains there are.
    pub count: u32,
}

/// What to put in [`MatterBuffers::colours`] for a linear sRGB colour.
pub fn own_colour(colour: [f32; 3]) -> u32 {
    let [r, g, b] = colour.map(|part| {
        // More of the 8 bits for dark colours, as in `matter.wgsl`.
        (libm::sqrtf(part.clamp(0.0, 1.0)) * 255.0 + 0.5) as u8
    });
    u32::from_le_bytes([r, g, b, 255])
}

/// Everything in a picture besides the grains.
#[derive(Clone, Copy, Debug, Default)]
pub struct Things<'a> {
    /// In 2D they cover the matter.
    pub solids: &'a [Batch<'a>],
    /// One can see through these. In 2D only their border is bright.
    pub glass: &'a [Batch<'a>],
}

/// `Scene` in `matter.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    view: [[f32; 4]; 4],
    projection: [[f32; 4]; 4],
    back: [[f32; 4]; 4],
    light: [[f32; 4]; 4],
    towards_light: [f32; 3],
    radius: f32,
    background: [f32; 3],
    floor: f32,
    centre: [f32; 3],
    reach: f32,
    size: [f32; 2],
    texel: f32,
    top_speed: f32,
    lines: f32,
    fine: u32,
    _pad: [f32; 2],
    looks: [Look; LOOKS],
}

const _: () = assert!(size_of::<Look>() == 32);
const _: () = assert!(std::mem::offset_of!(Uniform, towards_light) == 256);
const _: () = assert!(std::mem::offset_of!(Uniform, looks) == 336);
const _: () = assert!(size_of::<Uniform>() == 336 + 16 * 32);

/// Draws matter in 2D or 3D.
pub struct MatterRenderer<D: Dim> {
    way: Way,
    finish: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    canvas: Option<Canvas>,
    dim: PhantomData<D>,
}

enum Way {
    Flat(Flat),
    Deep(Box<Deep>),
}

struct Flat {
    clouds: wgpu::RenderPipeline,
    nearest: wgpu::RenderPipeline,
    compose: wgpu::RenderPipeline,
    solids: wgpu::RenderPipeline,
    glass: wgpu::RenderPipeline,
}

struct Deep {
    solid_shadows: wgpu::RenderPipeline,
    grain_shadows: wgpu::RenderPipeline,
    floor: wgpu::RenderPipeline,
    solids: wgpu::RenderPipeline,
    grains: wgpu::RenderPipeline,
    clear_grains: wgpu::RenderPipeline,
    thickness: wgpu::RenderPipeline,
    /// Across and up.
    smooth: [wgpu::RenderPipeline; 2],
    finish: [wgpu::RenderPipeline; 2],
    matter: wgpu::RenderPipeline,
    clear_matter: wgpu::RenderPipeline,
    /// The sides that face away from the camera, and the ones that face it.
    glass: [wgpu::RenderPipeline; 2],
    shadow_map: wgpu::TextureView,
    nearer: wgpu::Sampler,
    between: wgpu::Sampler,
}

/// The pictures on the way to the one that is shown.
struct Canvas {
    width: u32,
    height: u32,
    light: wgpu::Texture,
    /// The clouds of the grains in 2D, and what is behind clear matter in 3D.
    other_light: wgpu::Texture,
    depth: wgpu::TextureView,
    tint: wgpu::TextureView,
    /// 3D only from here on.
    far: [wgpu::TextureView; 2],
    thickness: wgpu::TextureView,
}

/// How a pipeline writes to one of its targets.
#[derive(Clone, Copy)]
enum Blend {
    Replace,
    Add,
    Over,
    /// The same for colours that are already multiplied with their alpha.
    OverMultiplied,
}

/// What a pipeline does with the depth of the picture.
#[derive(Clone, Copy, PartialEq)]
enum Depth {
    Ignore,
    Test,
    Write,
}

/// What differs between the pipelines.
struct Recipe<'a> {
    corner: &'a str,
    fill: Option<&'a str>,
    targets: &'a [(wgpu::TextureFormat, Blend)],
    depth: Depth,
    /// Whether it draws [`Solid`] things, and not grains or the whole picture.
    solids: bool,
    strip: bool,
    cull: Option<wgpu::Face>,
}

impl Recipe<'_> {
    const GRAINS: Self = Self {
        corner: "",
        fill: None,
        targets: &[],
        depth: Depth::Write,
        solids: false,
        strip: true,
        cull: None,
    };
    const SOLIDS: Self = Self {
        solids: true,
        strip: false,
        ..Self::GRAINS
    };
    const PICTURE: Self = Self {
        corner: "all_of_it",
        depth: Depth::Ignore,
        strip: false,
        ..Self::GRAINS
    };

    fn build(self, gpu: &GpuContext, shader: &wgpu::ShaderModule) -> wgpu::RenderPipeline {
        let vertex = wgpu::vertex_attr_array![
            0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32
        ];
        let solid = wgpu::vertex_attr_array![
            4 => Float32x3, 5 => Float32, 6 => Float32x4, 7 => Float32x3, 8 => Float32,
            9 => Float32x3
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
        let one = |src, dst| wgpu::BlendComponent {
            src_factor: src,
            dst_factor: dst,
            operation: wgpu::BlendOperation::Add,
        };
        let targets: Vec<_> = self
            .targets
            .iter()
            .map(|&(format, blend)| {
                let both = |src, dst| wgpu::BlendState {
                    color: one(src, dst),
                    alpha: one(wgpu::BlendFactor::One, dst),
                };
                Some(wgpu::ColorTargetState {
                    format,
                    blend: match blend {
                        Blend::Replace => None,
                        Blend::Add => Some(both(wgpu::BlendFactor::One, wgpu::BlendFactor::One)),
                        Blend::Over => Some(wgpu::BlendState::ALPHA_BLENDING),
                        Blend::OverMultiplied => Some(both(
                            wgpu::BlendFactor::One,
                            wgpu::BlendFactor::OneMinusSrcAlpha,
                        )),
                    },
                    write_mask: wgpu::ColorWrites::ALL,
                })
            })
            .collect();
        gpu.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(self.fill.unwrap_or(self.corner)),
                layout: None,
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some(self.corner),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: if self.solids { &buffers } else { &[] },
                },
                primitive: wgpu::PrimitiveState {
                    topology: if self.strip {
                        wgpu::PrimitiveTopology::TriangleStrip
                    } else {
                        wgpu::PrimitiveTopology::TriangleList
                    },
                    cull_mode: self.cull,
                    ..wgpu::PrimitiveState::default()
                },
                depth_stencil: (self.depth != Depth::Ignore).then(|| wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(self.depth == Depth::Write),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: self.fill.map(|fill| wgpu::FragmentState {
                    module: shader,
                    entry_point: Some(fill),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
    }
}

impl Flat {
    fn new(gpu: &GpuContext, shader: &wgpu::ShaderModule) -> Self {
        let light = &[(LIGHT_FORMAT, Blend::Over)];
        Self {
            clouds: Recipe {
                corner: "cloud",
                fill: Some("fill_cloud"),
                targets: &[(LIGHT_FORMAT, Blend::Add)],
                depth: Depth::Ignore,
                ..Recipe::GRAINS
            }
            .build(gpu, shader),
            nearest: Recipe {
                corner: "nearest",
                fill: Some("fill_nearest"),
                targets: &[(TINT, Blend::Replace)],
                ..Recipe::GRAINS
            }
            .build(gpu, shader),
            compose: Recipe {
                fill: Some("compose"),
                targets: light,
                ..Recipe::PICTURE
            }
            .build(gpu, shader),
            solids: Recipe {
                corner: "solid",
                fill: Some("fill_solid"),
                targets: light,
                depth: Depth::Ignore,
                ..Recipe::SOLIDS
            }
            .build(gpu, shader),
            glass: Recipe {
                corner: "solid",
                fill: Some("fill_glass"),
                targets: light,
                depth: Depth::Ignore,
                ..Recipe::SOLIDS
            }
            .build(gpu, shader),
        }
    }
}

impl Deep {
    fn new(gpu: &GpuContext, shader: &wgpu::ShaderModule) -> Self {
        let light = &[(LIGHT_FORMAT, Blend::Replace)];
        let ball = &[(FAR, Blend::Replace), (TINT, Blend::Replace)];
        let grains = |corner| {
            Recipe {
                corner,
                fill: Some("fill_grain"),
                targets: ball,
                ..Recipe::GRAINS
            }
            .build(gpu, shader)
        };
        let picture = |fill, targets| {
            Recipe {
                fill: Some(fill),
                targets,
                ..Recipe::PICTURE
            }
            .build(gpu, shader)
        };
        let far = &[(FAR, Blend::Replace)];
        Self {
            solid_shadows: Recipe {
                corner: "solid_shadow",
                ..Recipe::SOLIDS
            }
            .build(gpu, shader),
            grain_shadows: Recipe {
                corner: "grain_shadow",
                fill: Some("cut_out"),
                ..Recipe::GRAINS
            }
            .build(gpu, shader),
            floor: Recipe {
                corner: "floor_corner",
                fill: Some("fill_floor"),
                targets: light,
                strip: false,
                ..Recipe::GRAINS
            }
            .build(gpu, shader),
            solids: Recipe {
                corner: "solid",
                fill: Some("fill_solid"),
                targets: light,
                ..Recipe::SOLIDS
            }
            .build(gpu, shader),
            grains: grains("opaque_grain"),
            clear_grains: grains("clear_grain"),
            thickness: Recipe {
                corner: "clear_grain",
                fill: Some("fill_thickness"),
                targets: &[(THICKNESS, Blend::Add)],
                depth: Depth::Test,
                ..Recipe::GRAINS
            }
            .build(gpu, shader),
            smooth: ["smooth_across", "smooth_up"].map(|fill| picture(fill, far)),
            finish: ["finish_across", "finish_up"].map(|fill| picture(fill, far)),
            matter: picture("fill_matter", light),
            clear_matter: picture("fill_clear", light),
            glass: [
                ("inner_glass", wgpu::Face::Front),
                ("solid", wgpu::Face::Back),
            ]
            .map(|(corner, hidden)| {
                Recipe {
                    corner,
                    fill: Some("fill_glass"),
                    targets: &[(LIGHT_FORMAT, Blend::OverMultiplied)],
                    depth: Depth::Test,
                    cull: Some(hidden),
                    ..Recipe::SOLIDS
                }
                .build(gpu, shader)
            }),
            shadow_map: texture(gpu, "matter-shadows", DEPTH, SHADOWS, SHADOWS)
                .create_view(&wgpu::TextureViewDescriptor::default()),
            nearer: gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("matter-shadows"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                compare: Some(wgpu::CompareFunction::GreaterEqual),
                ..wgpu::SamplerDescriptor::default()
            }),
            between: gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("matter-behind"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..wgpu::SamplerDescriptor::default()
            }),
        }
    }
}

fn texture(
    gpu: &GpuContext,
    label: &str,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn view(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

impl Canvas {
    fn new(gpu: &GpuContext, width: u32, height: u32, deep: bool) -> Self {
        // Textures that 2D has no use for are as small as they can be.
        let [wide, high] = if deep { [width, height] } else { [1, 1] };
        let far = |label| view(&texture(gpu, label, FAR, wide, high));
        Self {
            width,
            height,
            light: texture(gpu, "matter-light", LIGHT_FORMAT, width, height),
            other_light: texture(gpu, "matter-other-light", LIGHT_FORMAT, width, height),
            depth: view(&texture(gpu, "matter-depth", DEPTH, width, height)),
            tint: view(&texture(gpu, "matter-tint", TINT, width, height)),
            far: [far("matter-far"), far("matter-far-too")],
            thickness: view(&texture(gpu, "matter-thickness", THICKNESS, wide, high)),
        }
    }
}

/// A pass that draws to `colours`, each cleared to a colour first if there is one. Depth is
/// cleared if `fresh`.
fn pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &str,
    colours: &[(&wgpu::TextureView, Option<wgpu::Color>)],
    depth: Option<(&wgpu::TextureView, bool)>,
) -> wgpu::RenderPass<'e> {
    let colours: Vec<_> = colours
        .iter()
        .map(|&(view, clear)| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: clear.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear),
                    store: wgpu::StoreOp::Store,
                },
            })
        })
        .collect();
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &colours,
        depth_stencil_attachment: depth.map(|(view, fresh)| {
            wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations {
                    load: if fresh {
                        wgpu::LoadOp::Clear(0.0)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }
        }),
        ..wgpu::RenderPassDescriptor::default()
    })
}

const NOTHING: Option<wgpu::Color> = Some(wgpu::Color::TRANSPARENT);

/// What one picture is made from.
struct Shot<'a> {
    gpu: &'a GpuContext,
    uniform: &'a wgpu::Buffer,
    canvas: &'a Canvas,
    grains: MatterBuffers<'a>,
    things: Things<'a>,
    /// All solids, then all glass.
    solids: wgpu::Buffer,
}

impl Shot<'_> {
    fn group(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipeline: &wgpu::RenderPipeline,
        index: u32,
        resources: &[wgpu::BindingResource<'_>],
    ) {
        let entries: Vec<_> = (0..)
            .zip(resources)
            .map(|(binding, resource)| wgpu::BindGroupEntry {
                binding,
                resource: resource.clone(),
            })
            .collect();
        self.group_of(pass, pipeline, index, &entries);
    }

    fn group_of(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipeline: &wgpu::RenderPipeline,
        index: u32,
        entries: &[wgpu::BindGroupEntry<'_>],
    ) {
        let group = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("matter"),
                layout: &pipeline.get_bind_group_layout(index),
                entries,
            });
        pass.set_bind_group(index, &group, &[]);
    }

    fn start(&self, pass: &mut wgpu::RenderPass<'_>, pipeline: &wgpu::RenderPipeline) {
        pass.set_pipeline(pipeline);
        self.group(pass, pipeline, 0, &[self.uniform.as_entire_binding()]);
    }

    fn draw_grains(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipeline: &wgpu::RenderPipeline,
        shadows: bool,
    ) {
        if self.grains.count == 0 {
            return;
        }
        self.start(pass, pipeline);
        let MatterBuffers {
            positions,
            velocities,
            labels,
            colours,
            count,
        } = self.grains;
        let entries: Vec<_> = (0..)
            .zip([positions, velocities, labels, colours])
            // Shadows have no colours.
            .filter(|(binding, _)| !shadows || [0, 2].contains(binding))
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        self.group_of(pass, pipeline, 1, &entries);
        pass.draw(0..4, 0..count);
    }

    /// Draw over the whole picture, from other pictures.
    fn draw_picture(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipeline: &wgpu::RenderPipeline,
        from: &[wgpu::BindingResource<'_>],
    ) {
        self.start(pass, pipeline);
        self.group(pass, pipeline, 2, from);
        pass.draw(0..3, 0..1);
    }

    /// Draw things with the pipeline that is set.
    fn draw_batches(&self, pass: &mut wgpu::RenderPass<'_>, glass: bool) {
        let Things {
            solids,
            glass: panes,
        } = self.things;
        let before: usize = solids.iter().map(|batch| batch.solids.len()).sum();
        let (batches, mut first) = if glass {
            (panes, before as u32)
        } else {
            (solids, 0)
        };
        for Batch { shape, solids } in batches {
            let last = first + solids.len() as u32;
            if last > first && shape.indices > 0 {
                pass.set_vertex_buffer(0, shape.vertices.slice(..));
                pass.set_vertex_buffer(1, self.solids.slice(..));
                pass.set_index_buffer(shape.triangles.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..shape.indices, 0, first..last);
            }
            first = last;
        }
    }
}

fn seen(view: &wgpu::TextureView) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::TextureView(view)
}

impl Flat {
    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        shot: &Shot<'_>,
        light: &wgpu::TextureView,
        background: wgpu::Color,
    ) {
        let Canvas {
            other_light,
            depth,
            tint,
            ..
        } = shot.canvas;
        let clouds = view(other_light);
        {
            let mut pass = pass(encoder, "matter-clouds", &[(&clouds, NOTHING)], None);
            shot.draw_grains(&mut pass, &self.clouds, false);
        }
        {
            let depth = Some((depth, true));
            let mut pass = pass(encoder, "matter-nearest", &[(tint, NOTHING)], depth);
            shot.draw_grains(&mut pass, &self.nearest, false);
        }
        let mut pass = pass(encoder, "matter", &[(light, Some(background))], None);
        shot.draw_picture(&mut pass, &self.compose, &[seen(&clouds), seen(tint)]);
        shot.start(&mut pass, &self.solids);
        shot.draw_batches(&mut pass, false);
        shot.start(&mut pass, &self.glass);
        shot.draw_batches(&mut pass, true);
    }
}

impl Deep {
    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        shot: &Shot<'_>,
        light: &wgpu::TextureView,
        background: wgpu::Color,
        style: &MatterStyle,
    ) {
        let canvas = shot.canvas;
        let depth = &canvas.depth;
        let shadows = [
            seen(&self.shadow_map),
            wgpu::BindingResource::Sampler(&self.nearer),
        ];
        {
            let map = Some((&self.shadow_map, true));
            let mut pass = pass(encoder, "matter-shadows", &[], map);
            shot.start(&mut pass, &self.solid_shadows);
            shot.draw_batches(&mut pass, false);
            shot.draw_grains(&mut pass, &self.grain_shadows, true);
        }
        {
            let depth = Some((depth, true));
            let mut pass = pass(
                encoder,
                "matter-solids",
                &[(light, Some(background))],
                depth,
            );
            if style.floor.is_some() {
                shot.start(&mut pass, &self.floor);
                shot.group(&mut pass, &self.floor, 3, &shadows);
                pass.draw(0..6, 0..1);
            }
            shot.start(&mut pass, &self.solids);
            shot.group(&mut pass, &self.solids, 3, &shadows);
            shot.draw_batches(&mut pass, false);
        }

        // Which materials are really there is not known here, only which could be.
        let softest = |clear: bool| {
            let looks = style
                .looks
                .iter()
                .filter(|look| (look.clear > 0.0) == clear);
            looks.map(|look| look.soft).fold(0.0, f32::max)
        };
        self.grains(encoder, shot, &self.grains, softest(false) > 0.0);
        {
            let mut pass = pass(encoder, "matter-opaque", &[(light, None)], None);
            let from = [seen(&canvas.far[0]), seen(&canvas.tint)];
            shot.start(&mut pass, &self.matter);
            shot.group(&mut pass, &self.matter, 3, &shadows);
            shot.draw_picture(&mut pass, &self.matter, &from);
        }

        if style.looks.iter().any(|look| look.clear > 0.0) {
            encoder.copy_texture_to_texture(
                canvas.light.as_image_copy(),
                canvas.other_light.as_image_copy(),
                canvas.light.size(),
            );
            let behind = view(&canvas.other_light);
            {
                let thickness = &[(&canvas.thickness, NOTHING)];
                let depth = Some((depth, false));
                let mut pass = pass(encoder, "matter-thickness", thickness, depth);
                shot.draw_grains(&mut pass, &self.thickness, false);
            }
            self.grains(encoder, shot, &self.clear_grains, softest(true) > 0.0);
            let mut pass = pass(encoder, "matter-clear", &[(light, None)], None);
            let from = [
                seen(&canvas.far[0]),
                seen(&canvas.tint),
                seen(&canvas.thickness),
                seen(&behind),
                wgpu::BindingResource::Sampler(&self.between),
            ];
            shot.start(&mut pass, &self.clear_matter);
            shot.group(&mut pass, &self.clear_matter, 3, &shadows);
            shot.draw_picture(&mut pass, &self.clear_matter, &from);
        }

        if !shot.things.glass.is_empty() {
            let depth = Some((depth, false));
            let mut pass = pass(encoder, "matter-glass", &[(light, None)], depth);
            for side in &self.glass {
                shot.start(&mut pass, side);
                shot.draw_batches(&mut pass, true);
            }
        }
    }

    /// How far away the nearest grains are, smoothed twice, and once more between the steps of
    /// that.
    fn grains(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        shot: &Shot<'_>,
        pipeline: &wgpu::RenderPipeline,
        soft: bool,
    ) {
        let Canvas {
            depth, tint, far, ..
        } = shot.canvas;
        {
            let targets = &[(&far[0], NOTHING), (tint, NOTHING)];
            let mut pass = pass(encoder, "matter-grains", targets, Some((depth, false)));
            shot.draw_grains(&mut pass, pipeline, false);
        }
        if !soft {
            return;
        }
        for [across, up] in [&self.smooth, &self.smooth, &self.finish] {
            for (pipeline, from, to) in [(across, &far[0], &far[1]), (up, &far[1], &far[0])] {
                let mut pass = pass(encoder, "matter-smooth", &[(to, NOTHING)], None);
                shot.draw_picture(&mut pass, pipeline, &[seen(from), seen(tint)]);
            }
        }
    }
}

impl<D: Dim> MatterRenderer<D> {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let own = if D::AXES == 2 {
            include_str!("shaders/matter_flat.wgsl")
        } else {
            include_str!("shaders/matter_deep.wgsl")
        };
        let source = [&prelude::<D>(), include_str!("shaders/matter.wgsl"), own].concat();
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("matter.wgsl"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        Self {
            way: if D::AXES == 2 {
                Way::Flat(Flat::new(gpu, &shader))
            } else {
                Way::Deep(Box::new(Deep::new(gpu, &shader)))
            },
            finish: Recipe {
                fill: Some("finish"),
                targets: &[(format, Blend::Replace)],
                ..Recipe::PICTURE
            }
            .build(gpu, &shader),
            uniform: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("matter-uniform"),
                size: size_of::<Uniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            canvas: None,
            dim: PhantomData,
        }
    }

    /// Record a picture of `grains` and `things`.
    #[expect(clippy::too_many_arguments, reason = "each one is something else")]
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        picture: Picture<'_>,
        camera: &Camera,
        style: &MatterStyle,
        grains: MatterBuffers<'_>,
        things: Things<'_>,
    ) {
        let fine = fineness(gpu, picture.width, picture.height);
        let [width, height] = [picture.width, picture.height].map(|side| side * fine);
        if let Some(canvas) = &self.canvas
            && (canvas.width, canvas.height) != (width, height)
        {
            self.canvas = None;
        }
        let deep = matches!(self.way, Way::Deep(_));
        let canvas = self
            .canvas
            .get_or_insert_with(|| Canvas::new(gpu, width, height, deep));

        let seen_from = camera.view();
        let (centre, reach) = style.stage;
        let towards_light = LIGHT.normalize();
        let from_light = directx::orthographic(-reach, reach, -reach, reach, 4.0 * reach, 0.0)
            * look_at_mat4(centre + towards_light * 3.0 * reach, centre, Vec3::X);
        let uniform = Uniform {
            view: seen_from.to_cols_array_2d(),
            projection: camera
                .projection(width as f32 / height as f32)
                .to_cols_array_2d(),
            back: seen_from.inverse().to_cols_array_2d(),
            light: from_light.to_cols_array_2d(),
            towards_light: towards_light.to_array(),
            radius: style.radius,
            background: style.background,
            floor: style.floor.unwrap_or_default(),
            centre: centre.to_array(),
            reach,
            size: [width as f32, height as f32],
            texel: 2.0 * reach / SHADOWS as f32,
            top_speed: style.top_speed.unwrap_or_default(),
            lines: style.lines,
            fine,
            _pad: [0.0; 2],
            looks: style.looks,
        };
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        let all = things.solids.iter().chain(things.glass);
        let solids: Vec<Solid> = all.flat_map(|batch| batch.solids).copied().collect();
        let shot = Shot {
            gpu,
            uniform: &self.uniform,
            canvas,
            grains,
            things,
            solids: gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("matter-solids"),
                    contents: bytemuck::cast_slice(&solids),
                    usage: wgpu::BufferUsages::VERTEX,
                }),
        };
        let light = view(&canvas.light);
        let [r, g, b] = style.background.map(f64::from);
        let background = wgpu::Color { r, g, b, a: 1.0 };
        match &self.way {
            Way::Flat(flat) => flat.encode(encoder, &shot, &light, background),
            Way::Deep(deep) => deep.encode(encoder, &shot, &light, background, style),
        }
        let mut pass = pass(encoder, "matter-finish", &[(picture.view, NOTHING)], None);
        shot.start(&mut pass, &self.finish);
        shot.group(&mut pass, &self.finish, 2, &[seen(&light)]);
        pass.draw(0..3, 0..1);
    }
}

/// How many pixels along each side to draw for one of the picture: two for smooth edges, or one
/// if the picture is so large that they would not show.
fn fineness(gpu: &GpuContext, width: u32, height: u32) -> u32 {
    let most = gpu.device.limits().max_texture_dimension_2d;
    let small = width.max(height) * 2 <= most && width * height * 4 <= MOST_PIXELS;
    if small { 2 } else { 1 }
}

#[cfg(test)]
mod tests {
    use ferron_core::glam::Vec2;
    use ferron_core::{D2, D3};
    use ferron_gpu::read_rgba8_texture;

    use super::*;
    use crate::solids::{Mesh, Shape};

    const SIZE: u32 = 128;

    const RED: [f32; 3] = [1.0, 0.0, 0.0];
    const GREEN: [f32; 3] = [0.0, 1.0, 0.0];

    /// A grain of a material with a velocity.
    #[derive(Clone, Copy)]
    struct Grain {
        at: Vec3,
        velocity: Vec3,
        material: u32,
    }

    /// Grains half a unit apart that fill a box.
    fn filled(lower: Vec3, upper: Vec3, material: u32) -> Vec<Grain> {
        let count = ((upper - lower) * 2.0).round().max(Vec3::ONE).as_uvec3();
        let mut grains = vec![];
        for z in 0..count.z {
            for y in 0..count.y {
                for x in 0..count.x {
                    let place = Vec3::new(x as f32, y as f32, z as f32) + 0.5;
                    grains.push(Grain {
                        at: lower + place * 0.5,
                        velocity: Vec3::ZERO,
                        material,
                    });
                }
            }
        }
        grains
    }

    fn style(looks: &[Look]) -> MatterStyle {
        let mut all = [Look::PLAIN; LOOKS];
        all[..looks.len()].copy_from_slice(looks);
        MatterStyle {
            radius: 0.25,
            looks: all,
            top_speed: None,
            background: [0.0, 0.0, 1.0],
            floor: None,
            lines: 1.0,
            stage: (Vec3::ZERO, 8.0),
        }
    }

    /// A square picture as linear colours.
    fn draw<D: Dim>(
        camera: &Camera,
        style: &MatterStyle,
        grains: &[Grain],
        own: &[(usize, [f32; 3])],
        solids: &[(Mesh, Solid)],
        glass: &[(Mesh, Solid)],
    ) -> Vec<Vec3> {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let target = texture(
            &gpu,
            "target",
            wgpu::TextureFormat::Rgba8UnormSrgb,
            SIZE,
            SIZE,
        );
        let buffer = |contents: &[u8]| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };
        let pack = |vector: fn(&Grain) -> Vec3| -> Vec<f32> {
            let all = grains.iter().map(vector);
            all.flat_map(|v| v.to_array().into_iter().take(D::AXES))
                .collect()
        };
        let labels: Vec<u32> = (0..)
            .zip(grains)
            .map(|(i, grain)| grain.material | i << 8)
            .collect();
        let mut colours = vec![0; grains.len()];
        for (i, colour) in own {
            colours[*i] = own_colour(*colour);
        }
        let shapes = |things: &[(Mesh, Solid)]| -> Vec<(Shape, Solid)> {
            things
                .iter()
                .map(|(mesh, solid)| (Shape::new(&gpu, mesh), *solid))
                .collect()
        };
        let [solids, glass] = [solids, glass].map(shapes);
        let batches = |things| -> Vec<Batch<'_>> {
            let things: &[(Shape, Solid)] = things;
            things
                .iter()
                .map(|(shape, solid)| Batch {
                    shape,
                    solids: std::slice::from_ref(solid),
                })
                .collect()
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        MatterRenderer::<D>::new(&gpu, target.format()).encode(
            &gpu,
            &mut encoder,
            Picture {
                view: &view(&target),
                width: SIZE,
                height: SIZE,
            },
            camera,
            style,
            MatterBuffers {
                positions: &buffer(bytemuck::cast_slice(&pack(|g| g.at))),
                velocities: &buffer(bytemuck::cast_slice(&pack(|g| g.velocity))),
                labels: &buffer(bytemuck::cast_slice(&labels)),
                colours: &buffer(bytemuck::cast_slice(&colours)),
                count: grains.len() as u32,
            },
            Things {
                solids: &batches(&solids),
                glass: &batches(&glass),
            },
        );
        gpu.queue.submit(Some(encoder.finish()));
        let linear = |byte: u8| {
            let part = f32::from(byte) / 255.0;
            if part <= 0.040_45 {
                part / 12.92
            } else {
                libm::powf((part + 0.055) / 1.055, 2.4)
            }
        };
        read_rgba8_texture(&gpu, &target, SIZE, SIZE)
            .expect("read the picture")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|[r, g, b, _]| Vec3::new(linear(*r), linear(*g), linear(*b)))
            .collect()
    }

    fn thing(position: [f32; 3], half: [f32; 3], colour: [f32; 3]) -> Solid {
        Solid {
            position,
            radius: 0.0,
            rotation: [0.0, 0.0, 0.0, 1.0],
            half,
            border: 0.25,
            colour,
            _pad: 0.0,
        }
    }

    /// 16 pixels for each unit, and y up.
    const FLAT: Camera = Camera::Flat {
        centre: Vec2::ZERO,
        height: 8.0,
    };

    /// From above, where x points right and z down. The target is in the middle.
    const ABOVE: Camera = Camera::Orbit {
        target: Vec3::ZERO,
        distance: 40.0,
        azimuth: 0.0,
        elevation: 1.57,
        fov: 0.2,
    };

    /// The mean colour around a place, for cameras that see 8 units.
    fn colour(pixels: &[Vec3], x: f32, y: f32) -> Vec3 {
        let place = |v: f32| ((v + 4.0) / 8.0 * SIZE as f32) as usize;
        let (column, row) = (place(x), place(-y));
        let mut sum = Vec3::ZERO;
        for dy in 0..4 {
            for dx in 0..4 {
                sum += pixels[(row + dy - 2) * SIZE as usize + column + dx - 2];
            }
        }
        sum / 16.0
    }

    #[test]
    fn flat_matter_covers_its_area() {
        let grains = filled(Vec3::new(-2.0, -1.0, 0.0), Vec3::new(2.0, 1.0, 0.0), 0);
        let looks = [
            Look {
                colour: RED,
                soft: 1.0,
                ..Look::PLAIN
            },
            Look {
                colour: GREEN,
                ..Look::PLAIN
            },
        ];
        let draw =
            |grains: &[Grain], own: &[_]| draw::<D2>(&FLAT, &style(&looks), grains, own, &[], &[]);
        let pixels = draw(&grains, &[]);
        let area = |pixels: &[Vec3]| pixels.iter().map(|p| p.x + p.y).sum::<f32>() / 256.0;
        println!("8 units of matter cover {}", area(&pixels));
        assert!((area(&pixels) / 8.0 - 1.0).abs() < 0.1);
        assert_eq!(colour(&pixels, 0.0, 0.0), Vec3::X, "no gaps between grains");
        assert_eq!(colour(&pixels, 3.0, 0.0), Vec3::Z);

        // A lone grain can be seen as well.
        let lone = draw(&grains[..1], &[]);
        println!("0.25 units of matter cover {}", area(&lone));
        assert!((0.15..0.35).contains(&area(&lone)));

        // Each grain has the colour of its material, or its own.
        let mut mixed = grains.clone();
        mixed.extend(filled(
            Vec3::new(-2.0, 1.0, 0.0),
            Vec3::new(2.0, 2.0, 0.0),
            1,
        ));
        let pixels = draw(&mixed, &[(8 * 5 + 4, [1.0, 1.0, 1.0])]);
        assert_eq!(colour(&pixels, 0.0, -0.5), Vec3::X);
        assert_eq!(colour(&pixels, -1.0, 1.6), Vec3::Y);
        assert_eq!(colour(&pixels, 0.25, 1.75), Vec3::ONE);
    }

    #[test]
    fn flat_things_cover_matter_and_glass_does_not() {
        let grains = filled(
            Vec3::splat(-2.0).with_z(0.0),
            Vec3::splat(2.0).with_z(0.0),
            0,
        );
        let looks = [Look {
            colour: RED,
            ..Look::PLAIN
        }];
        let block = [(Mesh::rectangle(), thing([0.0; 3], [1.0, 1.0, 0.0], GREEN))];
        let draw = |solids: &[_], glass: &[_]| {
            draw::<D2>(&FLAT, &style(&looks), &grains, &[], solids, glass)
        };
        let covered = colour(&draw(&block, &[]), 0.0, 0.0);
        let through = colour(&draw(&[], &block), 0.0, 0.0);
        assert!(covered.x == 0.0 && covered.y > 0.3, "{covered}");
        assert!(through.x > 0.7 && through.y > 0.05, "{through}");
    }

    #[test]
    fn matter_and_things_hide_and_shade_each_other() {
        let looks = [Look {
            colour: RED,
            soft: 2.0,
            ..Look::PLAIN
        }];
        let with_floor = MatterStyle {
            floor: Some(0.0),
            ..style(&looks)
        };
        let slab = |low: f32| {
            filled(
                Vec3::new(-1.0, low, -1.0),
                Vec3::new(1.0, low + 0.5, 1.0),
                0,
            )
        };
        let block = |y| [(Mesh::cuboid(), thing([0.0, y, 0.0], [0.5, 0.2, 0.5], GREEN))];
        let draw = |grains: &[Grain], solids: &[_]| {
            draw::<D3>(&ABOVE, &with_floor, grains, &[], solids, &[])
        };
        let below = draw(&slab(1.0), &block(0.5));
        let above = draw(&slab(1.0), &block(2.0));
        let middle = |pixels: &[Vec3]| colour(pixels, 0.0, 0.0);
        assert!(middle(&below).x > 0.3 && middle(&below).y < 0.01);
        assert!(middle(&above).y > 0.3 && middle(&above).x < 0.05);

        // The light comes from the right, the front and above, so shadows fall to the left and
        // the back: 0.5 to the left and 0.44 back for each unit of height.
        let floor = |pixels: &[Vec3], x: f32, z: f32| colour(pixels, x, -z).x;
        let shaded = draw(&slab(1.0), &[]);
        let (shadow, lit) = (floor(&shaded, -1.3, -0.7), floor(&shaded, 1.6, 1.4));
        println!("floor: {shadow} in the shadow of matter, {lit} next to it");
        assert!(shadow < 0.5 * lit);
        // And a thing shades the matter under it.
        let on_matter = draw(&slab(0.0), &block(2.0));
        let red = |x: f32, z: f32| colour(&on_matter, x, -z).x;
        let (shadow, lit) = (red(-0.75, -0.5), red(0.8, 0.7));
        println!("matter: {shadow} in the shadow of a block, {lit} next to it");
        assert!(shadow < 0.5 * lit);
    }

    #[test]
    fn soft_surfaces_are_smooth() {
        let grains = filled(Vec3::new(-2.0, -0.5, -2.0), Vec3::new(2.0, 0.0, 2.0), 0);
        let uneven = |soft| {
            let looks = [Look {
                soft,
                ..Look::PLAIN
            }];
            let pixels = draw::<D3>(&ABOVE, &style(&looks), &grains, &[], &[], &[]);
            // Inside, away from the edges.
            let row = SIZE as usize;
            let some: Vec<f32> = (row / 2 - 16..row / 2 + 16)
                .flat_map(|y| (row / 2 - 16..row / 2 + 16).map(move |x| y * row + x))
                .map(|i| pixels[i].x)
                .collect();
            let mean = some.iter().sum::<f32>() / some.len() as f32;
            let square = some.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>();
            libm::sqrtf(square / some.len() as f32) / mean
        };
        let (rough, smooth) = (uneven(0.0), uneven(6.0));
        println!("brightness varies by {rough} on grains, {smooth} when smoothed");
        assert!(rough > 0.1 && smooth < 0.02);
    }

    #[test]
    fn clear_matter_stops_light_by_its_thickness() {
        let looks = [Look {
            colour: [0.25, 0.5, 1.0],
            soft: 6.0,
            clear: 2.0,
            ..Look::PLAIN
        }];
        let clear = |thick: f32| {
            let grains = filled(Vec3::new(-2.0, -thick, -2.0), Vec3::new(2.0, 0.0, 2.0), 0);
            let bright = MatterStyle {
                background: [1.0; 3],
                ..style(&looks)
            };
            let pixels = draw::<D3>(&ABOVE, &bright, &grains, &[], &[], &[]);
            colour(&pixels, 0.0, 0.0)
        };
        for thick in [1.0, 2.0, 4.0] {
            let passes = clear(thick);
            let expected = Vec3::new(0.25, 0.5, 1.0).powf(thick / 2.0);
            println!("{thick} units let {passes} through, not {expected}");
            assert!((passes - expected).abs().max_element() < 0.05);
        }
    }

    #[test]
    fn fast_grains_can_be_told_from_slow_ones() {
        let mut grains = filled(Vec3::new(-2.0, -1.0, 0.0), Vec3::new(2.0, 1.0, 0.0), 0);
        for grain in &mut grains {
            if grain.at.x > 0.0 {
                grain.velocity = Vec3::new(3.0, -4.0, 0.0);
            }
        }
        let fast = MatterStyle {
            top_speed: Some(5.0),
            ..style(&[Look::PLAIN])
        };
        let pixels = draw::<D2>(&FLAT, &fast, &grains, &[], &[], &[]);
        let (slow, quick) = (colour(&pixels, -1.0, 0.0), colour(&pixels, 1.0, 0.0));
        assert!(slow.max_element() < 0.3 && quick.min_element() > 0.6);
    }
}
