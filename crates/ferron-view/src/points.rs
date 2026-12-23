//! Drawing the particles of a simulation straight from its GPU buffers.

use std::marker::PhantomData;

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
// `wgpu` has the clip space of DirectX.
use ferron_core::glam::camera::rh::proj::directx;
use ferron_core::glam::{Mat4, Vec2, Vec3};
use ferron_gpu::{GpuContext, prelude};

/// Colours in a [`PointStyle`].
pub const COLOURS: usize = 16;

const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Samples for each pixel in 3D, where the smooth edge of a ball becomes a number of samples.
/// Blending would need the balls sorted from back to front.
const SAMPLES: u32 = 4;

/// Where to look from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PointCamera {
    /// Straight at a flat world.
    Flat {
        /// What is in the middle of the picture.
        centre: Vec2,
        /// How much of the world fits in the picture from top to bottom.
        height: f32,
    },
    /// From a point on a sphere around the target, with y up.
    Orbit {
        /// What is in the middle of the picture.
        target: Vec3,
        /// How far away the camera is.
        distance: f32,
        /// The way around the target in radians, 0 on the side of z.
        azimuth: f32,
        /// The angle above the horizon in radians, between -pi/2 and pi/2.
        elevation: f32,
        /// The angle that fits in the picture from top to bottom, in radians.
        fov: f32,
    },
}

impl PointCamera {
    /// From the world to the camera, which looks along -z.
    pub fn view(&self) -> Mat4 {
        match *self {
            Self::Flat { centre, .. } => Mat4::from_translation(-centre.extend(0.0)),
            Self::Orbit {
                target,
                distance,
                azimuth,
                elevation,
                ..
            } => {
                Mat4::from_translation(Vec3::new(0.0, 0.0, -distance))
                    * Mat4::from_rotation_x(elevation)
                    * Mat4::from_rotation_y(-azimuth)
                    * Mat4::from_translation(-target)
            }
        }
    }

    /// From the camera to the picture, for a width of `aspect` times the height. In 3D
    /// the nearest things have a depth of 1 and the furthest 0.
    pub fn projection(&self, aspect: f32) -> Mat4 {
        match *self {
            Self::Flat { height, .. } => {
                let half = Vec2::new(height * aspect, height) / 2.0;
                directx::orthographic(-half.x, half.x, -half.y, half.y, -1.0, 1.0)
            }
            Self::Orbit { distance, fov, .. } => {
                directx::perspective_infinite_reverse(fov, aspect, distance * 1e-3)
            }
        }
    }
}

/// The outline of a point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointShape {
    /// A disc in 2D, a ball in 3D.
    Round,
    /// A paper dart that points where it is going.
    Dart,
}

/// What decides which of the colours in a [`PointStyle`] a point has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColourBy {
    /// The lowest 4 bits of its label.
    Label,
    /// Where it is going. The colours are spaced evenly around a full turn from x to y in 2D, and
    /// from x to z in 3D, where points on their way up are also lighter and those on their way
    /// down darker.
    Direction,
}

/// What points look like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointStyle {
    /// Radius of a point, in the units of the world.
    pub radius: f32,
    /// What their outline is.
    pub shape: PointShape,
    /// Linear sRGB colours.
    pub colours: [[f32; 3]; COLOURS],
    /// Which of the colours a point has.
    pub colour_by: ColourBy,
    /// Linear sRGB colour behind the points.
    pub background: [f32; 3],
    /// Distances from the camera at which points start to get darker, and at which they are
    /// darkest.
    pub fade: [f32; 2],
}

/// The points to draw.
#[derive(Clone, Copy, Debug)]
pub struct PointBuffers<'a> {
    /// `D::AXES` packed `f32` for each point.
    pub positions: &'a wgpu::Buffer,
    /// As packed as the positions.
    pub velocities: &'a wgpu::Buffer,
    /// One `u32` for each point.
    pub labels: &'a wgpu::Buffer,
    /// How many points there are.
    pub count: u32,
    /// Draw the points where they will be in this much time if they keep going, or where they
    /// were if it is negative. For pictures between two steps.
    pub ahead: f32,
}

/// The picture to draw to.
#[derive(Clone, Copy, Debug)]
pub struct PointTarget<'a> {
    /// All of it is covered.
    pub view: &'a wgpu::TextureView,
    /// Its width in pixels.
    pub width: u32,
    /// Its height in pixels.
    pub height: u32,
}

/// `Points` in `points.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    view: [[f32; 4]; 4],
    projection: [[f32; 4]; 4],
    radius: f32,
    height: f32,
    fade: [f32; 2],
    ahead: f32,
    dart: u32,
    by_direction: u32,
    _pad: u32,
    colours: [[f32; 4]; COLOURS],
}

const _: () = assert!(size_of::<Uniform>() == 2 * 64 + 32 + 256);
const _: () = assert!(std::mem::offset_of!(Uniform, colours) == 160);

/// Draws points, flat in 2D and as lit balls that hide each other in 3D.
pub struct PointRenderer<D: Dim> {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    format: wgpu::TextureFormat,
    /// Samples of colour and depth, as large as the last picture. 3D only.
    samples: Option<[wgpu::Texture; 2]>,
    dim: PhantomData<D>,
}

impl<D: Dim> PointRenderer<D> {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let source = [&prelude::<D>(), include_str!("shaders/points.wgsl")].concat();
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("points.wgsl"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipeline = gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("points"),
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
                depth_stencil: (D::AXES == 3).then(|| wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: if D::AXES == 3 {
                    wgpu::MultisampleState {
                        count: SAMPLES,
                        mask: !0,
                        alpha_to_coverage_enabled: true,
                    }
                } else {
                    wgpu::MultisampleState::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fill"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: (D::AXES == 2).then_some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
        Self {
            pipeline,
            uniform: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("points-uniform"),
                size: size_of::<Uniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            format,
            samples: None,
            dim: PhantomData,
        }
    }

    /// Record a picture of `points`.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: PointTarget<'_>,
        camera: &PointCamera,
        style: &PointStyle,
        points: PointBuffers<'_>,
    ) {
        let PointTarget {
            view,
            width,
            height,
        } = target;
        let uniform = Uniform {
            view: camera.view().to_cols_array_2d(),
            projection: camera
                .projection(width as f32 / height as f32)
                .to_cols_array_2d(),
            radius: style.radius,
            height: height as f32,
            fade: style.fade,
            ahead: points.ahead,
            dart: u32::from(style.shape == PointShape::Dart),
            by_direction: u32::from(style.colour_by == ColourBy::Direction),
            _pad: 0,
            colours: style.colours.map(|[r, g, b]| [r, g, b, 1.0]),
        };
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("points"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: points.positions.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: points.velocities.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: points.labels.as_entire_binding(),
                },
            ],
        });
        let samples = (D::AXES == 3).then(|| {
            self.samples(gpu, width, height)
                .each_ref()
                .map(|texture| texture.create_view(&wgpu::TextureViewDescriptor::default()))
        });
        let [r, g, b] = style.background.map(f64::from);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("points"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: samples.as_ref().map_or(view, |[colour, _]| colour),
                depth_slice: None,
                resolve_target: samples.is_some().then_some(view),
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 1.0 }),
                    store: if samples.is_some() {
                        wgpu::StoreOp::Discard
                    } else {
                        wgpu::StoreOp::Store
                    },
                },
            })],
            depth_stencil_attachment: samples.as_ref().map(|[_, depth]| {
                wgpu::RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..4, 0..points.count);
    }

    /// Textures for the samples of colour and depth, made again if the size changed.
    fn samples(&mut self, gpu: &GpuContext, width: u32, height: u32) -> &[wgpu::Texture; 2] {
        if self
            .samples
            .as_ref()
            .is_some_and(|[colour, _]| (colour.width(), colour.height()) != (width, height))
        {
            self.samples = None;
        }
        self.samples.get_or_insert_with(|| {
            [("points-colour", self.format), ("points-depth", DEPTH)].map(|(label, format)| {
                gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: SAMPLES,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_2;

    use ferron_core::{D2, D3};
    use ferron_gpu::read_rgba8_texture;
    use wgpu::util::DeviceExt as _;

    use super::*;

    /// Where a point ends up in the picture: x and y from -1 to 1, y up.
    fn on_screen(camera: &PointCamera, aspect: f32, point: Vec3) -> Vec2 {
        (camera.projection(aspect) * camera.view())
            .project_point3(point)
            .truncate()
    }

    #[test]
    fn cameras_put_points_where_they_belong() {
        let flat = PointCamera::Flat {
            centre: Vec2::new(3.0, 5.0),
            height: 4.0,
        };
        let orbit = |azimuth, elevation| PointCamera::Orbit {
            target: Vec3::new(1.0, 2.0, 3.0),
            distance: 10.0,
            azimuth,
            elevation,
            fov: FRAC_PI_2,
        };
        for (camera, point, expected) in [
            (flat, Vec3::new(3.0, 5.0, 0.0), Vec2::ZERO),
            (flat, Vec3::new(3.0, 7.0, 0.0), Vec2::Y),
            (flat, Vec3::new(7.0, 5.0, 0.0), Vec2::X),
            (orbit(0.7, 0.3), Vec3::new(1.0, 2.0, 3.0), Vec2::ZERO),
            // From the side of z, x points right and y up.
            (orbit(0.0, 0.0), Vec3::new(1.0, 12.0, 3.0), Vec2::Y),
            (orbit(0.0, 0.0), Vec3::new(21.0, 2.0, 3.0), Vec2::X),
            // From the side of x, z points left.
            (orbit(FRAC_PI_2, 0.0), Vec3::new(1.0, 2.0, 23.0), -Vec2::X),
            // From above, z points down.
            (orbit(0.0, FRAC_PI_2), Vec3::new(1.0, 2.0, 13.0), -Vec2::Y),
        ] {
            let got = on_screen(&camera, 2.0, point);
            assert!(got.distance(expected) < 1e-5, "{camera:?}: {got}");
        }
    }

    /// Draw two moving points of radius 1 on a small square picture and return its pixels.
    /// `points` is where they get to in the time they are drawn ahead.
    fn draw<D: Dim>(camera: &PointCamera, points: [Vec3; 2]) -> Vec<[u8; 4]> {
        let velocity = Vec3::new(3.0, -2.0, 1.0);
        draw_as::<D>(PointShape::Round, ColourBy::Label, velocity, camera, points)
    }

    fn draw_as<D: Dim>(
        shape: PointShape,
        colour_by: ColourBy,
        velocity: Vec3,
        camera: &PointCamera,
        points: [Vec3; 2],
    ) -> Vec<[u8; 4]> {
        const SIZE: u32 = 64;
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let ahead = 0.5;
        let pack = |vectors: [Vec3; 2]| -> Vec<f32> {
            vectors
                .iter()
                .flat_map(|v| v.to_array().into_iter().take(D::AXES))
                .collect()
        };
        let buffer = |contents| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };
        let mut colours = [[0.0; 3]; COLOURS];
        colours[0] = [1.0, 0.0, 0.0];
        colours[1] = [0.0, 1.0, 0.0];
        colours[4] = [1.0, 1.0, 0.0];
        colours[8] = [1.0, 0.0, 1.0];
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
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        PointRenderer::<D>::new(&gpu, target.format()).encode(
            &gpu,
            &mut encoder,
            PointTarget {
                view: &target.create_view(&Default::default()),
                width: SIZE,
                height: SIZE,
            },
            camera,
            &PointStyle {
                radius: 1.0,
                shape,
                colours,
                colour_by,
                background: [0.0, 0.0, 1.0],
                fade: [1e6, 2e6],
            },
            PointBuffers {
                positions: &buffer(bytemuck::cast_slice(&pack(
                    points.map(|p| p - velocity * ahead),
                ))),
                velocities: &buffer(bytemuck::cast_slice(&pack([velocity; 2]))),
                // Only the lowest bits are the colour.
                labels: &buffer(bytemuck::cast_slice(&[0x100_u32, 0x201])),
                count: 2,
                ahead,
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
    fn flat_points_are_round_and_have_the_right_size() {
        let camera = PointCamera::Flat {
            centre: Vec2::ZERO,
            height: 8.0,
        };
        let pixels = draw::<D2>(
            &camera,
            [Vec3::new(-2.0, 0.0, 0.0), Vec3::new(2.0, 2.0, 0.0)],
        );
        let count = |colour| pixels.iter().filter(|p| **p == colour).count();
        // A radius of 8 pixels, and the smooth edge takes half a pixel off that: 177 pixels,
        // more or less.
        for colour in [[255, 0, 0, 255], [0, 255, 0, 255]] {
            let count = count(colour);
            assert!((160..=190).contains(&count), "{count} pixels of {colour:?}");
        }
        // The first one is left of the middle, the second right of it and higher.
        assert_eq!(pixels[32 * 64 + 16], [255, 0, 0, 255]);
        assert_eq!(pixels[16 * 64 + 48], [0, 255, 0, 255]);
        assert_eq!(pixels[0], [0, 0, 255, 255]);
    }

    #[test]
    fn darts_point_where_they_go() {
        let camera = PointCamera::Flat {
            centre: Vec2::ZERO,
            height: 8.0,
        };
        // In the middle of a pixel, of which there are 8 for each unit.
        let points = [Vec3::new(0.0625, -0.0625, 0.0), Vec3::splat(100.0)];
        // Which way they go, which way that is in the picture, and the colour for it.
        for (velocity, (x, y), colour) in [
            (Vec3::X, (1, 0), [255, 0, 0, 255]),
            (Vec3::Y, (0, -1), [255, 255, 0, 255]),
            (Vec3::NEG_X, (-1, 0), [255, 0, 255, 255]),
        ] {
            let pixels = draw_as::<D2>(
                PointShape::Dart,
                ColourBy::Direction,
                velocity * 3.0,
                &camera,
                points,
            );
            // `ahead` pixels forward from the middle and `aside` to the right.
            let at = |ahead: i32, aside: i32| {
                let column = 32 + x * ahead - y * aside;
                let row = 32 + y * ahead + x * aside;
                pixels[(row * 64 + column) as usize]
            };
            let nothing = [0, 0, 255, 255];
            assert_eq!(at(0, 0), colour, "{velocity}");
            assert_eq!(at(3, 0), colour, "{velocity}");
            assert_eq!(at(4, 3), nothing, "{velocity}");
            for side in [-3, 3] {
                assert_eq!(at(-4, side), colour, "{velocity}");
            }
            assert_eq!(at(-6, 0), nothing, "{velocity}");
        }
    }

    /// In 3D, colours go around from x to z.
    #[test]
    fn balls_show_where_they_go() {
        let camera = PointCamera::Orbit {
            target: Vec3::ZERO,
            distance: 10.0,
            azimuth: 0.0,
            elevation: 0.0,
            fov: 1.0,
        };
        let middle = |velocity| {
            let points = [Vec3::ZERO, Vec3::splat(100.0)];
            draw_as::<D3>(
                PointShape::Round,
                ColourBy::Direction,
                velocity,
                &camera,
                points,
            )[32 * 64 + 32]
        };
        let lit = |[r, g, b, _]: [u8; 4]| [r > 50, g > 50, b > 50];
        assert_eq!(lit(middle(Vec3::X)), [true, false, false]);
        assert_eq!(lit(middle(Vec3::Z)), [true, true, false]);
        assert_eq!(lit(middle(Vec3::Y)), [true, true, true]);
    }

    #[test]
    fn near_balls_hide_far_ones() {
        let camera = PointCamera::Orbit {
            target: Vec3::ZERO,
            distance: 10.0,
            azimuth: 0.0,
            elevation: 0.0,
            fov: 1.0,
        };
        let (near, far) = (Vec3::new(0.0, 0.0, 3.0), Vec3::new(0.0, 0.0, -3.0));
        // Whichever is drawn first.
        for (points, red) in [([near, far], true), ([far, near], false)] {
            let [r, g, _, _] = draw::<D3>(&camera, points)[32 * 64 + 32];
            assert_eq!(r > g, red, "red {r}, green {g}");
        }
    }

    /// The smooth edge of a ball lets the ball behind it through, not the background.
    #[test]
    fn edges_blend_with_what_is_behind_them() {
        let camera = PointCamera::Orbit {
            target: Vec3::ZERO,
            distance: 6.0,
            azimuth: 0.0,
            elevation: 0.0,
            fov: 0.7,
        };
        let (left, right) = (Vec3::new(-0.5, 0.0, 0.1), Vec3::new(0.5, 0.0, 0.0));
        for points in [[left, right], [right, left]] {
            let pixels = draw::<D3>(&camera, points);
            for x in 25..40 {
                let pixel = pixels[32 * 64 + x];
                assert_eq!(pixel[2], 0, "{pixel:?} in column {x}");
            }
        }
    }
}
