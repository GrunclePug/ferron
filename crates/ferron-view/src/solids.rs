//! Drawing solid things: boxes, balls, capsules and any other mesh. In 2D they are flat with a
//! border, in 3D they are lit and cast shadows.

use std::f32::consts::FRAC_PI_4;

use bytemuck::{Pod, Zeroable};
use ferron_core::glam::Vec3;
use ferron_core::glam::camera::rh::proj::directx;
use ferron_core::glam::camera::rh::view::look_at_mat4;
use ferron_gpu::GpuContext;
use wgpu::util::DeviceExt as _;

use crate::camera::{Camera, DEPTH, Picture, SAMPLES, Samples};

/// Pixels along each side of the shadow map.
const SHADOWS: u32 = 2048;

/// Where the light comes from. Not a unit vector.
pub(crate) const LIGHT: Vec3 = Vec3::new(0.45, 0.9, 0.4);

/// A corner of a [`Mesh`]. It ends up at `core * half + round * radius` of the [`Solid`], so one
/// mesh does for boxes and capsules of every size.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Vertex {
    /// What `half` stretches.
    pub core: [f32; 3],
    /// What `radius` stretches. On an outline of any other form it points outwards, and is as
    /// long as it has to be to reach a border of width 1.
    pub round: [f32; 3],
    /// A unit vector. Straight ahead in 2D.
    pub normal: [f32; 3],
    /// In 2D: 0 on the outline, 1 on the inner side of the border, 2 on what is inside of it.
    /// In 3D: 2.
    pub part: f32,
}

/// Triangles in the coordinates of a thing.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    /// The corners.
    pub vertices: Vec<Vertex>,
    /// Three corners for each triangle.
    pub triangles: Vec<[u32; 3]>,
}

const INSIDE: f32 = 2.0;

impl Mesh {
    /// A ball in 3D.
    pub fn ball() -> Self {
        Self::swept([false; 3], 5)
    }

    /// A box with round edges in 3D. `radius` counts on top of `half`.
    pub fn cuboid() -> Self {
        Self::swept([true; 3], 1)
    }

    /// A capsule along y in 3D.
    pub fn capsule() -> Self {
        Self::swept([false, true, false], 4)
    }

    /// Everything that a ball touches while it moves along some of the axes. `parts` is how many
    /// steps it takes for an eighth of the way around.
    fn swept(along: [bool; 3], parts: u16) -> Self {
        // Places on one side of a cube, from edge to edge: the way the ball has moved, and the
        // angle on it.
        let line = |along: bool| -> Vec<(f32, f32)> {
            let parts = i32::from(parts);
            let angle = |i: i32| FRAC_PI_4 * i as f32 / parts as f32;
            let half = |sign: i32, from: i32| {
                let way = if along { sign as f32 } else { 0.0 };
                (from..=parts).map(move |i| (way, angle(i) * sign as f32))
            };
            let mut line: Vec<_> = half(-1, 0).collect();
            line.reverse();
            // The middle is there twice if the ball has moved.
            line.extend(half(1, if along { 0 } else { 1 }));
            line
        };
        let mut mesh = Self::default();
        for axis in 0..3 {
            let [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
            let [across, up] = [line(along[u]), line(along[v])];
            for side in [-1.0, 1.0] {
                let first = mesh.vertices.len() as u32;
                for (up, up_angle) in &up {
                    for (across, across_angle) in &across {
                        let mut core = [0.0; 3];
                        core[axis] = if along[axis] { side } else { 0.0 };
                        core[u] = *across;
                        core[v] = *up;
                        let mut round = [0.0; 3];
                        round[axis] = side;
                        round[u] = libm::tanf(*across_angle);
                        round[v] = libm::tanf(*up_angle);
                        let round = Vec3::from_array(round).normalize().to_array();
                        mesh.vertices.push(Vertex {
                            core,
                            round,
                            normal: round,
                            part: INSIDE,
                        });
                    }
                }
                let wide = across.len() as u32;
                for row in 0..up.len() as u32 - 1 {
                    for column in 0..wide - 1 {
                        let [a, b] = [0, 1].map(|i| first + row * wide + column + i);
                        let [c, d] = [a + wide, b + wide];
                        mesh.triangles.extend(if side > 0.0 {
                            [[a, b, d], [a, d, c]]
                        } else {
                            [[a, d, b], [a, c, d]]
                        });
                    }
                }
            }
        }
        mesh
    }

    /// A cylinder along y in 3D, with a radius of 1 in `half` as well.
    pub fn cylinder() -> Self {
        Self::turned(&[[0.0, -1.0], [1.0, -1.0], [1.0, 1.0], [0.0, 1.0]])
    }

    /// A cone along y in 3D, with its tip up and a radius of 1 in `half` as well.
    pub fn cone() -> Self {
        Self::turned(&[[0.0, -1.0], [1.0, -1.0], [0.0, 1.0]])
    }

    /// What a line makes when it turns around y. It goes up, as distances from the axis and
    /// heights.
    fn turned(line: &[[f32; 2]]) -> Self {
        const PARTS: u16 = 24;
        let mut mesh = Self::default();
        for ends in line.windows(2) {
            let [[a, low], [b, high]] = [ends[0], ends[1]];
            let length = libm::hypotf(b - a, high - low);
            let slope = [(high - low) / length, (a - b) / length];
            let first = mesh.vertices.len() as u32;
            for i in 0..=PARTS {
                let angle = f32::from(i) / f32::from(PARTS) * 8.0 * FRAC_PI_4;
                let (sin, cos) = libm::sincosf(angle);
                let normal = [cos * slope[0], slope[1], sin * slope[0]];
                for [out, up] in [[a, low], [b, high]] {
                    let corner = [cos * out, up, sin * out];
                    mesh.vertices.push(fixed(corner, normal));
                }
            }
            for i in 0..u32::from(PARTS) {
                let [a, b, c, d] = [0, 1, 2, 3].map(|j| first + 2 * i + j);
                mesh.triangles.extend([[a, b, c], [c, b, d]]);
            }
        }
        mesh
    }

    /// Something in 3D with flat sides.
    pub fn faceted(corners: &[[f32; 3]], triangles: &[[u32; 3]]) -> Self {
        let mut mesh = Self::default();
        for triangle in triangles {
            let [a, b, c] = triangle.map(|i| Vec3::from_array(corners[i as usize]));
            let normal = (b - a).cross(c - a).normalize_or_zero().to_array();
            let first = mesh.vertices.len() as u32;
            mesh.vertices
                .extend([a, b, c].map(|corner| fixed(corner.to_array(), normal)));
            mesh.triangles.push([first, first + 1, first + 2]);
        }
        mesh
    }

    /// Something in 3D that looks smooth, such as a cloth.
    pub fn smooth(corners: &[[f32; 3]], triangles: &[[u32; 3]]) -> Self {
        let mut normals = vec![Vec3::ZERO; corners.len()];
        for triangle in triangles {
            let [a, b, c] = triangle.map(|i| Vec3::from_array(corners[i as usize]));
            // Larger triangles count more.
            let normal = (b - a).cross(c - a);
            for i in triangle {
                normals[*i as usize] += normal;
            }
        }
        Self {
            vertices: corners
                .iter()
                .zip(normals)
                .map(|(corner, normal)| fixed(*corner, normal.normalize_or_zero().to_array()))
                .collect(),
            triangles: triangles.to_vec(),
        }
    }

    /// A disc in 2D.
    pub fn disc() -> Self {
        Self::swept_flat([false; 2])
    }

    /// A rectangle with round corners in 2D. `radius` counts on top of `half`.
    pub fn rectangle() -> Self {
        Self::swept_flat([true; 2])
    }

    /// A capsule along y in 2D.
    pub fn stadium() -> Self {
        Self::swept_flat([false, true])
    }

    /// Everything that a disc touches while it moves along some of the axes.
    fn swept_flat(along: [bool; 2]) -> Self {
        const PARTS: u16 = 8;
        let mut outline = vec![];
        for (quarter, signs) in [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]]
            .into_iter()
            .enumerate()
        {
            for i in 0..=PARTS {
                let part = f32::from(i) / f32::from(PARTS);
                let (sin, cos) = libm::sincosf((quarter as f32 + part) * 2.0 * FRAC_PI_4);
                let core = [0, 1].map(|axis| if along[axis] { signs[axis] } else { 0.0 });
                outline.push((core, [cos, sin]));
            }
        }
        let count = outline.len() as u32;
        let fan: Vec<_> = (2..count).map(|i| [0, i - 1, i]).collect();
        let ring: Vec<_> = (0..count).map(|i| [i, (i + 1) % count]).collect();
        Self::flat(&outline, &fan, &ring)
    }

    /// Something in 2D without holes in its outline, whose corners go around it to the left.
    pub fn polygon(corners: &[[f32; 2]]) -> Self {
        let count = corners.len() as u32;
        let fan: Vec<_> = (2..count).map(|i| [0, i - 1, i]).collect();
        let ring: Vec<_> = (0..count).map(|i| [i, (i + 1) % count]).collect();
        Self::sheet(corners, &fan, &ring)
    }

    /// Something in 2D from triangles, with the lines around it to the left.
    pub fn sheet(corners: &[[f32; 2]], triangles: &[[u32; 3]], outline: &[[u32; 2]]) -> Self {
        // The two sides next to each corner, as they point outwards.
        let mut sides = vec![[[0.0_f32; 2]; 2]; corners.len()];
        for [from, to] in outline {
            let [a, b] = [from, to].map(|i| corners[*i as usize]);
            let along = [b[0] - a[0], b[1] - a[1]];
            let length = libm::hypotf(along[0], along[1]).max(f32::MIN_POSITIVE);
            let out = [along[1] / length, -along[0] / length];
            sides[*from as usize][1] = out;
            sides[*to as usize][0] = out;
        }
        let corners: Vec<_> = corners
            .iter()
            .zip(sides)
            .map(|(corner, [a, b])| {
                // The point that is 1 away from both sides, or not much further at a sharp one.
                let both = [a[0] + b[0], a[1] + b[1]];
                let scale = 2.0 / (both[0] * both[0] + both[1] * both[1]).max(0.5);
                (*corner, both.map(|x| x * scale))
            })
            .collect();
        Self::flat(&corners, triangles, outline)
    }

    /// Put a border along `outline` around some triangles.
    fn flat(
        corners: &[([f32; 2], [f32; 2])],
        triangles: &[[u32; 3]],
        outline: &[[u32; 2]],
    ) -> Self {
        let corner = |i: u32, part: f32| {
            let ([x, y], [across, up]) = corners[i as usize];
            Vertex {
                core: [x, y, 0.0],
                round: [across, up, 0.0],
                normal: [0.0, 0.0, 1.0],
                part,
            }
        };
        let mut mesh = Self {
            vertices: (0..corners.len() as u32)
                .map(|i| corner(i, INSIDE))
                .collect(),
            triangles: triangles.to_vec(),
        };
        for [from, to] in outline {
            let first = mesh.vertices.len() as u32;
            mesh.vertices.extend([
                corner(*from, 0.0),
                corner(*to, 0.0),
                corner(*from, 1.0),
                corner(*to, 1.0),
            ]);
            mesh.triangles
                .extend([[0, 1, 3], [0, 3, 2]].map(|t| t.map(|i| first + i)));
        }
        mesh
    }
}

/// A corner that only `half` moves.
fn fixed(core: [f32; 3], normal: [f32; 3]) -> Vertex {
    Vertex {
        core,
        round: [0.0; 3],
        normal,
        part: INSIDE,
    }
}

/// A [`Mesh`] on the GPU.
#[derive(Debug)]
pub struct Shape {
    pub(crate) vertices: wgpu::Buffer,
    pub(crate) triangles: wgpu::Buffer,
    /// Three for each triangle.
    pub(crate) indices: u32,
}

impl Shape {
    /// Copy a mesh.
    pub fn new(gpu: &GpuContext, mesh: &Mesh) -> Self {
        let buffer = |label, contents, usage| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage,
                })
        };
        Self {
            vertices: buffer(
                "solid-vertices",
                bytemuck::cast_slice(&mesh.vertices),
                wgpu::BufferUsages::VERTEX,
            ),
            triangles: buffer(
                "solid-triangles",
                bytemuck::cast_slice(&mesh.triangles),
                wgpu::BufferUsages::INDEX,
            ),
            indices: mesh.triangles.len() as u32 * 3,
        }
    }
}

/// One thing to draw. `Solid` in `solids.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Solid {
    /// Where its middle is.
    pub position: [f32; 3],
    /// How round it is. Things without a radius keep the form of their mesh. Those with only a
    /// radius get a stripe, so that one can see them spin.
    pub radius: f32,
    /// A unit quaternion, with the real part last.
    pub rotation: [f32; 4],
    /// Half its size along each of its own axes, without the radius.
    pub half: [f32; 3],
    /// Width of the border. 2D only.
    pub border: f32,
    /// Linear sRGB.
    pub colour: [f32; 3],
    /// Not used.
    pub _pad: f32,
}

const _: () = assert!(size_of::<Solid>() == 64);
const _: () = assert!(size_of::<Vertex>() == 40);

/// Things with the same mesh.
#[derive(Clone, Copy, Debug)]
pub struct Batch<'a> {
    /// The mesh.
    pub shape: &'a Shape,
    /// Every place to draw it. In 2D, later ones cover earlier ones.
    pub solids: &'a [Solid],
}

/// What the world around things looks like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolidStyle {
    /// Linear sRGB colour behind them.
    pub background: [f32; 3],
    /// Height of a floor with lines one unit apart that goes on into the distance. 3D only.
    pub floor: Option<f32>,
    /// The middle of what casts shadows, and how far it reaches. 3D only.
    pub stage: (Vec3, f32),
}

/// `Scene` in `solids.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    camera: [[f32; 4]; 4],
    light: [[f32; 4]; 4],
    eye: [f32; 3],
    /// 1 in 3D, 0 in 2D.
    deep: f32,
    towards_light: [f32; 3],
    floor: f32,
    background: [f32; 3],
    reach: f32,
    centre: [f32; 3],
    /// Side of a pixel of the shadow map in the world.
    texel: f32,
}

const _: () = assert!(size_of::<Uniform>() == 192);

/// Draws solid things.
pub struct SolidRenderer {
    solids: wgpu::RenderPipeline,
    floor: wgpu::RenderPipeline,
    shadows: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    scene: wgpu::BindGroup,
    shadow_map: wgpu::TextureView,
    lit: wgpu::BindGroup,
    format: wgpu::TextureFormat,
    samples: Samples,
}

impl SolidRenderer {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::include_wgsl!("shaders/solids.wgsl"));
        let scene_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("solids-scene"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let lit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("solids-lit"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let layout = |groups: &[Option<&wgpu::BindGroupLayout>]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("solids"),
                bind_group_layouts: groups,
                immediate_size: 0,
            })
        };
        let lit = layout(&[Some(&scene_layout), Some(&lit_layout)]);
        let unlit = layout(&[Some(&scene_layout)]);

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
        let targets = [Some(wgpu::ColorTargetState::from(format))];
        // Only what has colours is lit and has several samples.
        let pipeline = |corner: &str, fill: Option<&str>, buffers: &[_]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(corner),
                layout: Some(if fill.is_some() { &lit } else { &unlit }),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(corner),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers,
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    // In 2D everything is at the same depth, and what comes later is on top.
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: if fill.is_some() { SAMPLES } else { 1 },
                    ..wgpu::MultisampleState::default()
                },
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

        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("solids-uniform"),
            size: size_of::<Uniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_map = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("solids-shadows"),
                size: wgpu::Extent3d {
                    width: SHADOWS,
                    height: SHADOWS,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("solids-shadows"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::GreaterEqual),
            ..wgpu::SamplerDescriptor::default()
        });
        Self {
            solids: pipeline("solid", Some("fill_solid"), &buffers),
            floor: pipeline("floor", Some("fill_floor"), &[]),
            shadows: pipeline("shadow", None, &buffers),
            scene: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("solids-scene"),
                layout: &scene_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                }],
            }),
            lit: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("solids-lit"),
                layout: &lit_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&shadow_map),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                ],
            }),
            uniform,
            shadow_map,
            format,
            samples: Samples::default(),
        }
    }

    /// Record a picture of everything in `batches`, in that order.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        picture: Picture<'_>,
        camera: &Camera,
        style: &SolidStyle,
        batches: &[Batch<'_>],
    ) {
        let Picture {
            view,
            width,
            height,
        } = picture;
        let deep = matches!(camera, Camera::Orbit { .. });
        let seen = camera.view();
        let (centre, reach) = style.stage;
        let light = LIGHT.normalize();
        // Things up to three times as far away as the stage reaches cast shadows on it.
        let from_light = directx::orthographic(-reach, reach, -reach, reach, 4.0 * reach, 0.0)
            * look_at_mat4(centre + light * 3.0 * reach, centre, Vec3::X);
        let uniform = Uniform {
            camera: (camera.projection(width as f32 / height as f32) * seen).to_cols_array_2d(),
            light: from_light.to_cols_array_2d(),
            eye: seen.inverse().transform_point3(Vec3::ZERO).to_array(),
            deep: f32::from(u8::from(deep)),
            towards_light: light.to_array(),
            floor: style.floor.unwrap_or_default(),
            background: style.background,
            reach,
            centre: centre.to_array(),
            texel: 2.0 * reach / SHADOWS as f32,
        };
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        let solids: Vec<Solid> = batches.iter().flat_map(|b| b.solids).copied().collect();
        let solids = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("solids"),
                contents: bytemuck::cast_slice(&solids),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let draw = |pass: &mut wgpu::RenderPass<'_>| {
            let mut first = 0;
            for Batch {
                shape,
                solids: some,
            } in batches
            {
                let last = first + some.len() as u32;
                if last > first && shape.indices > 0 {
                    pass.set_vertex_buffer(0, shape.vertices.slice(..));
                    pass.set_vertex_buffer(1, solids.slice(..));
                    pass.set_index_buffer(shape.triangles.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..shape.indices, 0, first..last);
                }
                first = last;
            }
        };

        if deep {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("solids-shadows"),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_map,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..wgpu::RenderPassDescriptor::default()
            });
            pass.set_pipeline(&self.shadows);
            pass.set_bind_group(0, &self.scene, &[]);
            draw(&mut pass);
        }

        let [colour, depth] = self.samples.views(gpu, self.format, width, height);
        let [r, g, b] = style.background.map(f64::from);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("solids"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &colour,
                depth_slice: None,
                resolve_target: Some(view),
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 1.0 }),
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
            ..wgpu::RenderPassDescriptor::default()
        });
        pass.set_bind_group(0, &self.scene, &[]);
        pass.set_bind_group(1, &self.lit, &[]);
        if deep && style.floor.is_some() {
            pass.set_pipeline(&self.floor);
            pass.draw(0..6, 0..1);
        }
        pass.set_pipeline(&self.solids);
        draw(&mut pass);
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::glam::Vec2;
    use ferron_gpu::read_rgba8_texture;

    use super::*;

    const SIZE: u32 = 64;

    /// Draw some things on a small square picture and return its pixels.
    fn draw(camera: &Camera, floor: Option<f32>, things: &[(&Mesh, Solid)]) -> Vec<[u8; 4]> {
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
        let shapes: Vec<_> = things.iter().map(|(m, _)| Shape::new(&gpu, m)).collect();
        let batches: Vec<_> = shapes
            .iter()
            .zip(things)
            .map(|(shape, (_, solid))| Batch {
                shape,
                solids: std::slice::from_ref(solid),
            })
            .collect();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        SolidRenderer::new(&gpu, target.format()).encode(
            &gpu,
            &mut encoder,
            Picture {
                view: &target.create_view(&Default::default()),
                width: SIZE,
                height: SIZE,
            },
            camera,
            &SolidStyle {
                background: [0.0, 0.0, 1.0],
                floor,
                stage: (Vec3::ZERO, 8.0),
            },
            &batches,
        );
        gpu.queue.submit(Some(encoder.finish()));
        read_rgba8_texture(&gpu, &target, SIZE, SIZE)
            .expect("read the picture")
            .as_chunks()
            .0
            .to_vec()
    }

    fn at(position: [f32; 3], half: [f32; 3], radius: f32, colour: [f32; 3]) -> Solid {
        Solid {
            position,
            radius,
            rotation: [0.0, 0.0, 0.0, 1.0],
            half,
            border: 0.25,
            colour,
            _pad: 0.0,
        }
    }

    const RED: [f32; 3] = [1.0, 0.0, 0.0];
    const GREEN: [f32; 3] = [0.0, 1.0, 0.0];

    /// 8 pixels for each unit, and y up.
    const FLAT: Camera = Camera::Flat {
        centre: Vec2::ZERO,
        height: 8.0,
    };

    fn pixel(pixels: &[[u8; 4]], x: f32, y: f32) -> [u8; 4] {
        let place = |v: f32| ((v + 4.0) * 8.0) as usize;
        pixels[(SIZE as usize - 1 - place(y)) * SIZE as usize + place(x)]
    }

    #[test]
    fn flat_things_have_the_right_size_and_a_border() {
        let square = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        for (mesh, half, radius, area) in [
            (Mesh::rectangle(), [1.4, 0.9, 0.0], 0.1, 6.0),
            (Mesh::disc(), [0.0; 3], 1.5, 7.07),
            (Mesh::stadium(), [0.0, 1.0, 0.0], 1.0, 7.14),
            (Mesh::polygon(&square), [1.0; 3], 0.0, 4.0),
        ] {
            let pixels = draw(
                &FLAT,
                None,
                &[(&mesh, at([0.5, 0.5, 0.0], half, radius, RED))],
            );
            let count = |is: fn(u8) -> bool| {
                let some = pixels.iter().filter(|p| is(p[0]) && p[1] == 0);
                some.count() as f32 / 64.0
            };
            let all = count(|red| red > 128);
            assert!((all / area - 1.0).abs() < 0.06, "{all} instead of {area}");
            // The border and what is inside of it.
            assert!(count(|red| red == 255) > area * 0.2);
            assert!(count(|red| (150..160).contains(&red)) > area * 0.4);
            assert_eq!(pixel(&pixels, -3.9, -3.9), [0, 0, 255, 255]);
        }
    }

    #[test]
    fn flat_things_turn_and_cover_earlier_ones() {
        let disc = Mesh::disc();
        let mut turned = at([0.0; 3], [0.0; 3], 2.0, RED);
        // A quarter to the left, so the stripe goes up.
        turned.rotation = [0.0, 0.0, 0.5_f32.sqrt(), 0.5_f32.sqrt()];
        let pixels = draw(&FLAT, None, &[(&disc, turned)]);
        assert_eq!(pixel(&pixels, 0.05, 1.0), [255, 0, 0, 255]);
        assert_ne!(pixel(&pixels, 1.0, 0.05), [255, 0, 0, 255]);

        let small = at([0.0; 3], [0.0; 3], 1.0, GREEN);
        let pixels = draw(&FLAT, None, &[(&disc, turned), (&disc, small)]);
        assert_eq!(pixel(&pixels, 0.5, 0.5)[0], 0);
        assert_eq!(pixel(&pixels, 1.4, 0.5)[1], 0);
    }

    #[test]
    fn things_hide_each_other_and_cast_shadows() {
        // From above, where x points right and z down.
        let camera = Camera::Orbit {
            target: Vec3::ZERO,
            distance: 20.0,
            azimuth: 0.0,
            elevation: 1.5,
            fov: 0.4,
        };
        let cuboid = Mesh::cuboid();
        let low = at([0.0, 0.5, 0.0], [0.9, 0.4, 0.9], 0.1, RED);
        let high = at([0.0, 2.0, 0.0], [0.4, 0.4, 0.4], 0.1, GREEN);
        for things in [
            [(&cuboid, low), (&cuboid, high)],
            [(&cuboid, high), (&cuboid, low)],
        ] {
            let pixels = draw(&camera, Some(0.0), &things);
            let [r, g, _, _] = pixel(&pixels, 0.0, 0.0);
            assert!(g > 2 * r, "the high one is behind the low one");
            let floor = |x, y| u32::from(pixel(&pixels, x, y)[1]);
            // The light comes from the right and the front, above.
            let (shadow, lit) = (floor(-1.3, 0.35), floor(1.4, -0.35));
            assert!(
                shadow * 3 < lit * 2,
                "{shadow} in the shadow, {lit} next to it"
            );
        }
    }

    #[test]
    fn meshes_are_closed_and_point_outwards() {
        for (name, mesh) in [
            ("ball", Mesh::ball()),
            ("cuboid", Mesh::cuboid()),
            ("capsule", Mesh::capsule()),
            ("cylinder", Mesh::cylinder()),
            ("cone", Mesh::cone()),
        ] {
            let place = |i: u32| {
                let vertex = mesh.vertices[i as usize];
                Vec3::from_array(vertex.core) + Vec3::from_array(vertex.round) * 0.5
            };
            let mut volume = 0.0;
            for triangle in &mesh.triangles {
                let [a, b, c] = triangle.map(place);
                let normal = Vec3::from_array(mesh.vertices[triangle[0] as usize].normal);
                let facing = (b - a).cross(c - a);
                // Some triangles at the tip of a cone have no area.
                assert!(facing.dot(normal) > -1e-6, "{name} is inside out");
                volume += a.dot(b.cross(c)) / 6.0;
            }
            // Of the round thing itself, whose edges its mesh cuts a little.
            let ball = std::f32::consts::PI / 6.0;
            let expected = match name {
                "ball" => ball,
                "capsule" => ball + 2.0 * std::f32::consts::FRAC_PI_4,
                "cylinder" => 2.0 * std::f32::consts::PI,
                "cone" => 2.0 / 3.0 * std::f32::consts::PI,
                _ => 8.0 + 6.0 * 4.0 * 0.5 + 12.0 * 2.0 * std::f32::consts::PI / 16.0 + ball,
            };
            assert!(
                (volume / expected - 1.0).abs() < 0.04,
                "{name}: {volume}, not {expected}"
            );
        }
    }
}
