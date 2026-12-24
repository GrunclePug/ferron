//! Drawing the particles of a liquid as one smooth surface, straight from its GPU buffers.
//!
//! In 3D that happens in screen space: the particles are drawn as balls, their depths are smoothed
//! with a narrow-range filter (Truong and Yuksel 2018), and rays bend and bounce off the result.
//! Light loses colour on its way through. In 2D the particles add up to how full each place is.

use std::marker::PhantomData;

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_core::glam::Vec3;
use ferron_core::glam::camera::rh::proj::directx;
use ferron_core::glam::camera::rh::view::look_at_mat4;
use ferron_gpu::{GpuContext, prelude};
use wgpu::util::DeviceExt as _;

use crate::camera::{Camera, DEPTH, Picture};
use crate::solids::{LIGHT, Solid};

/// Kinds of liquid in a [`LiquidStyle`].
pub const LOOKS: usize = 8;

/// Pixels along each side of the picture of what the liquid keeps of the light.
const SHADE: u32 = 512;

/// Adds up how much liquid there is.
const AMOUNT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Distances from the camera.
const SURFACE: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// Rounds of smoothing.
const ROUNDS: usize = 2;

/// What a liquid and the world around it look like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiquidStyle {
    /// Distance between particles where they fill space.
    pub spacing: f32,
    /// Linear sRGB colour of each kind of liquid. In 3D it is what is left of white light that went
    /// through `deep` of it.
    pub colours: [[f32; 3]; LOOKS],
    /// See `colours`. 3D only.
    pub deep: f32,
    /// How much of the light that gets lost in the liquid comes back out, from 0 for clear ones to
    /// 1 for milk. 3D only.
    pub haze: f32,
    /// The speed at which the liquid is whitest. 2D only.
    pub fast: f32,
    /// Linear sRGB colour behind everything.
    pub background: [f32; 3],
    /// Height of a floor that goes on into the distance. 3D only.
    pub floor: Option<f32>,
    /// Distance between the lines on the floor.
    pub tile: f32,
    /// The middle of what is there, and how far it reaches.
    pub stage: (Vec3, f32),
}

/// The liquid to draw.
#[derive(Clone, Copy, Debug)]
pub struct LiquidBuffers<'a> {
    /// `D::AXES` packed `f32` for each particle.
    pub positions: &'a wgpu::Buffer,
    /// As packed as the positions.
    pub velocities: &'a wgpu::Buffer,
    /// One `u32` for each particle. The lowest 8 bits are its kind. Those from [`LOOKS`] on are not
    /// drawn.
    pub labels: &'a wgpu::Buffer,
    /// How many particles there are.
    pub count: u32,
    /// Draw the particles where they will be in this much time if they keep going, or where they
    /// were if it is negative. For pictures between two steps.
    pub ahead: f32,
}

/// `Scene` in `liquid.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    view: [[f32; 4]; 4],
    projection: [[f32; 4]; 4],
    light: [[f32; 4]; 4],
    eye: [f32; 3],
    spacing: f32,
    towards_light: [f32; 3],
    floor: f32,
    background: [f32; 3],
    tile: f32,
    centre: [f32; 3],
    reach: f32,
    size: [f32; 2],
    ahead: f32,
    things: u32,
    deep: f32,
    haze: f32,
    fast: f32,
    turned: u32,
    colours: [[f32; 4]; LOOKS],
}

const _: () = assert!(size_of::<Uniform>() == 288 + 16 * LOOKS);
const _: () = assert!(std::mem::offset_of!(Uniform, size) == 256);
const _: () = assert!(std::mem::offset_of!(Uniform, colours) == 288);

/// The textures that a picture goes through. All are as large as it.
struct Between {
    size: (u32, u32),
    /// The balls. 3D only.
    depth: Option<wgpu::TextureView>,
    /// Their surface, before and after a round of smoothing.
    surface: Option<[wgpu::TextureView; 2]>,
    /// How far the nearest thing is. 3D only.
    front: Option<wgpu::TextureView>,
    amount: wgpu::TextureView,
}

/// What only 3D needs.
struct Deep {
    front: wgpu::RenderPipeline,
    balls: wgpu::RenderPipeline,
    unpack: wgpu::RenderPipeline,
    smooth: [wgpu::RenderPipeline; 3],
    /// The liquid as the light sees it.
    shade: wgpu::TextureView,
    /// How far the nearest thing is from where the light is.
    shade_front: wgpu::TextureView,
    sampler: wgpu::Sampler,
    /// For the light instead of the camera.
    uniform: wgpu::Buffer,
}

/// Draws a liquid, and solid things around and inside of it.
pub struct LiquidRenderer<D: Dim> {
    spots: wgpu::RenderPipeline,
    picture: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    deep: Option<Deep>,
    between: Option<Between>,
    dim: PhantomData<D>,
}

fn texture(
    gpu: &GpuContext,
    label: &str,
    format: wgpu::TextureFormat,
    (width, height): (u32, u32),
) -> wgpu::TextureView {
    gpu.device
        .create_texture(&wgpu::TextureDescriptor {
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
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// Bind what `pipeline` uses to group 0.
fn bind(
    gpu: &GpuContext,
    pipeline: &wgpu::RenderPipeline,
    entries: &[(u32, wgpu::BindingResource<'_>)],
) -> wgpu::BindGroup {
    let entries: Vec<_> = entries
        .iter()
        .map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: resource.clone(),
        })
        .collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("liquid"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

/// Draw to `colour`, starting with nothing.
fn pass(
    encoder: &mut wgpu::CommandEncoder,
    colour: Option<&wgpu::TextureView>,
    depth: Option<&wgpu::TextureView>,
    pipeline: &wgpu::RenderPipeline,
    group: &wgpu::BindGroup,
    [corners, instances]: [u32; 2],
) {
    let colour = colour.map(|view| wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
            store: wgpu::StoreOp::Store,
        },
    });
    let targets = [colour];
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("liquid"),
        color_attachments: if depth.is_some() { &[] } else { &targets },
        depth_stencil_attachment: depth.map(|view| wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..corners, 0..instances);
}

impl<D: Dim> LiquidRenderer<D> {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let own = if D::AXES == 2 {
            include_str!("shaders/liquid_flat.wgsl")
        } else {
            include_str!("shaders/liquid_deep.wgsl")
        };
        let source = [&prelude::<D>(), include_str!("shaders/liquid.wgsl"), own].concat();
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("liquid.wgsl"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let add = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        // Without a format, only the depth is drawn.
        let pipeline = |vertex: &str, fragment: &str, format: Option<wgpu::TextureFormat>| {
            let blend = (vertex == "spot_corner").then_some(wgpu::BlendState {
                color: add,
                alpha: add,
            });
            let target = format.map(|format| wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            });
            let targets = [target];
            gpu.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(fragment),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(vertex),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[],
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: if vertex == "everywhere" {
                            wgpu::PrimitiveTopology::TriangleList
                        } else {
                            wgpu::PrimitiveTopology::TriangleStrip
                        },
                        ..Default::default()
                    },
                    depth_stencil: format.is_none().then(|| wgpu::DepthStencilState {
                        format: DEPTH,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::Greater),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(fragment),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: if format.is_some() { &targets } else { &[] },
                    }),
                    multiview_mask: None,
                    cache: None,
                })
        };
        let uniform = || {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("liquid-uniform"),
                size: size_of::<Uniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let deep = (D::AXES == 3).then(|| Deep {
            front: pipeline("everywhere", "nearest_thing", Some(SURFACE)),
            balls: pipeline("ball_corner", "ball", None),
            unpack: pipeline("everywhere", "unpack", Some(SURFACE)),
            smooth: ["smooth_across", "smooth_down", "smooth_rest"]
                .map(|entry| pipeline("everywhere", entry, Some(SURFACE))),
            shade: texture(gpu, "liquid-shade", AMOUNT, (SHADE, SHADE)),
            shade_front: texture(gpu, "liquid-shade-front", SURFACE, (SHADE, SHADE)),
            sampler: gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("liquid-shade"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..wgpu::SamplerDescriptor::default()
            }),
            uniform: uniform(),
        });
        let picture = if D::AXES == 2 {
            "flat_picture"
        } else {
            "deep_picture"
        };
        Self {
            spots: pipeline("spot_corner", "spot", Some(AMOUNT)),
            picture: pipeline("everywhere", picture, Some(format)),
            uniform: uniform(),
            deep,
            between: None,
            dim: PhantomData,
        }
    }

    /// Record a picture of a liquid. In 2D, later things cover earlier ones, and all of them cover
    /// the liquid. The radius of a thing counts on top of its size, as for a round box.
    #[expect(clippy::too_many_arguments, reason = "each says something else")]
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        camera: &Camera,
        style: &LiquidStyle,
        liquid: LiquidBuffers<'_>,
        things: &[Solid],
    ) {
        let size = (target.width, target.height);
        if self.between.as_ref().is_none_or(|old| old.size != size) {
            let deep = D::AXES == 3;
            self.between = Some(Between {
                size,
                depth: deep.then(|| texture(gpu, "liquid-balls", DEPTH, size)),
                surface: deep.then(|| {
                    ["", "-smooth"].map(|_| texture(gpu, "liquid-surface", SURFACE, size))
                }),
                front: deep.then(|| texture(gpu, "liquid-front", SURFACE, size)),
                amount: texture(gpu, "liquid-amount", AMOUNT, size),
            });
        }
        let between = self.between.as_ref().expect("made above if missing");

        let view = camera.view();
        let (centre, reach) = style.stage;
        // For the light, everything is in a box around the stage.
        let sun = centre + LIGHT.normalize() * reach * 2.0;
        let light_view = look_at_mat4(sun, centre, Vec3::Y);
        let light_projection =
            directx::orthographic(-reach, reach, -reach, reach, 0.0, 4.0 * reach);
        let uniform = Uniform {
            view: view.to_cols_array_2d(),
            projection: camera
                .projection(target.width as f32 / target.height as f32)
                .to_cols_array_2d(),
            light: (light_projection * light_view).to_cols_array_2d(),
            eye: view.inverse().transform_point3(Vec3::ZERO).to_array(),
            spacing: style.spacing,
            towards_light: LIGHT.normalize().to_array(),
            // Further down than any ray gets.
            floor: style.floor.unwrap_or(-1e30),
            background: style.background,
            tile: style.tile,
            centre: centre.to_array(),
            reach,
            size: [target.width as f32, target.height as f32],
            ahead: liquid.ahead,
            things: things.len() as u32,
            deep: style.deep,
            haze: style.haze,
            fast: style.fast,
            turned: 0,
            colours: style.colours.map(|[r, g, b]| [r, g, b, 1.0]),
        };
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        // An empty buffer can't be bound.
        let nothing = [Solid::zeroed()];
        let things = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("liquid-things"),
                contents: bytemuck::cast_slice(if things.is_empty() { &nothing } else { things }),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let show = wgpu::BindingResource::TextureView;
        let particles = |pipeline, uniform: &wgpu::Buffer, front: Option<_>| {
            let mut entries = vec![
                (0, uniform.as_entire_binding()),
                (2, liquid.positions.as_entire_binding()),
                (3, liquid.velocities.as_entire_binding()),
                (4, liquid.labels.as_entire_binding()),
            ];
            entries.extend(front.map(|front| (10, show(front))));
            bind(gpu, pipeline, &entries)
        };
        let own = || (0, self.uniform.as_entire_binding());

        let front = between.front.as_ref();
        let nearest = |encoder: &mut _, uniform: &wgpu::Buffer, to| {
            if let Some(deep) = &self.deep {
                let entries = [
                    (0, uniform.as_entire_binding()),
                    (1, things.as_entire_binding()),
                ];
                let group = bind(gpu, &deep.front, &entries);
                pass(encoder, to, None, &deep.front, &group, [3, 1]);
            }
        };
        nearest(encoder, &self.uniform, front);
        let group = particles(&self.spots, &self.uniform, front);
        let spots = [4, liquid.count];
        let amount = &between.amount;
        pass(encoder, Some(amount), None, &self.spots, &group, spots);
        let mut last = vec![own(), (1, things.as_entire_binding())];
        if let (Some(deep), Some(depth), Some(surface)) =
            (&self.deep, &between.depth, &between.surface)
        {
            let lit = Uniform {
                view: light_view.to_cols_array_2d(),
                projection: light_projection.to_cols_array_2d(),
                eye: sun.to_array(),
                size: [SHADE as f32; 2],
                turned: 1,
                ..uniform
            };
            gpu.record_write(encoder, &deep.uniform, &[lit]);
            let front = Some(&deep.shade_front);
            nearest(encoder, &deep.uniform, front);
            let group = particles(&self.spots, &deep.uniform, front);
            pass(encoder, Some(&deep.shade), None, &self.spots, &group, spots);

            let group = particles(&deep.balls, &self.uniform, None);
            pass(encoder, None, Some(depth), &deep.balls, &group, spots);
            let group = bind(gpu, &deep.unpack, &[own(), (5, show(depth))]);
            let [raw, smooth] = surface;
            pass(encoder, Some(raw), None, &deep.unpack, &group, [3, 1]);
            let [across, down, rest] = &deep.smooth;
            let mut from_to = [raw, smooth];
            for pipeline in [across, down].repeat(ROUNDS).into_iter().chain([rest]) {
                let group = bind(gpu, pipeline, &[own(), (6, show(from_to[0]))]);
                pass(encoder, Some(from_to[1]), None, pipeline, &group, [3, 1]);
                from_to.reverse();
            }
            last.extend([
                (6, show(from_to[0])),
                (7, show(amount)),
                (8, show(&deep.shade)),
                (9, wgpu::BindingResource::Sampler(&deep.sampler)),
            ]);
        } else {
            last.push((5, show(amount)));
        }
        let group = bind(gpu, &self.picture, &last);
        pass(
            encoder,
            Some(target.view),
            None,
            &self.picture,
            &group,
            [3, 1],
        );
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::glam::Vec2;
    use ferron_core::{D2, D3};
    use ferron_gpu::read_rgba8_texture;

    use super::*;

    const SIZE: u32 = 96;
    const SPACING: f32 = 0.05;
    const COLOURS: [[f32; 3]; 2] = [[0.1, 0.5, 0.9], [0.9, 0.4, 0.05]];

    const FRONT: Camera = Camera::Flat {
        centre: Vec2::ZERO,
        height: 2.0,
    };
    const AHEAD: Camera = Camera::Orbit {
        target: Vec3::ZERO,
        distance: 6.0,
        azimuth: 0.0,
        elevation: 0.0,
        fov: 0.3,
    };

    /// Particles that fill a box, with their labels.
    fn block(lower: Vec3, upper: Vec3, label: u32) -> Vec<(Vec3, u32)> {
        let counts = ((upper - lower) / SPACING).round().max(Vec3::ONE);
        let mut out = vec![];
        for x in 0..counts.x as u32 {
            for y in 0..counts.y as u32 {
                for z in 0..counts.z as u32 {
                    let place = Vec3::new(x as f32, y as f32, z as f32) + 0.5;
                    out.push((lower + place * SPACING, label));
                }
            }
        }
        out
    }

    fn slab(position: Vec3, half: Vec3) -> Solid {
        Solid {
            position: position.to_array(),
            radius: 0.0,
            rotation: [0.0, 0.0, 0.0, 1.0],
            half: half.to_array(),
            border: 0.0,
            colour: [0.8, 0.1, 0.1],
            _pad: 0.0,
        }
    }

    /// Linear colours of a picture in front of white. The particles get to where they should be in
    /// the time they are drawn ahead.
    fn draw<D: Dim>(camera: &Camera, particles: &[(Vec3, u32)], things: &[Solid]) -> Vec<[f32; 3]> {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let velocity = Vec3::new(0.4, -0.3, 0.2);
        let ahead = 0.5;
        let pack = |v: Vec3| v.to_array().into_iter().take(D::AXES);
        let positions: Vec<f32> = particles
            .iter()
            .flat_map(|(place, _)| pack(*place - velocity * ahead))
            .collect();
        let velocities: Vec<f32> = particles.iter().flat_map(|_| pack(velocity)).collect();
        // Only the lowest bits are the kind.
        let labels: Vec<u32> = particles.iter().map(|(_, label)| label | 0x500).collect();
        let buffer = |contents| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };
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
        let mut colours = [[0.0; 3]; LOOKS];
        colours[..2].copy_from_slice(&COLOURS);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        LiquidRenderer::<D>::new(&gpu, target.format()).encode(
            &gpu,
            &mut encoder,
            Picture {
                view: &target.create_view(&Default::default()),
                width: SIZE,
                height: SIZE,
            },
            camera,
            &LiquidStyle {
                spacing: SPACING,
                colours,
                deep: 1.0,
                haze: 0.0,
                fast: 1e6,
                background: [1.0; 3],
                floor: None,
                tile: 1.0,
                stage: (Vec3::ZERO, 2.0),
            },
            LiquidBuffers {
                positions: &buffer(bytemuck::cast_slice(&positions)),
                velocities: &buffer(bytemuck::cast_slice(&velocities)),
                labels: &buffer(bytemuck::cast_slice(&labels)),
                count: particles.len() as u32,
                ahead,
            },
            things,
        );
        gpu.queue.submit(Some(encoder.finish()));
        let bytes = read_rgba8_texture(&gpu, &target, SIZE, SIZE).expect("read the picture");
        let linear = |byte: u8| libm::powf((f32::from(byte) / 255.0 + 0.055) / 1.055, 2.4);
        let pixels = bytes.as_chunks::<4>().0.iter();
        pixels.map(|&[r, g, b, _]| [r, g, b].map(linear)).collect()
    }

    fn at(pixels: &[[f32; 3]], x: u32, y: u32) -> [f32; 3] {
        pixels[(y * SIZE + x) as usize]
    }

    fn assert_near(got: [f32; 3], expected: [f32; 3], off: f32) {
        let near = got.iter().zip(expected).all(|(a, b)| (a - b).abs() < off);
        assert!(near, "{got:?} instead of {expected:?}");
    }

    #[test]
    fn a_flat_liquid_fills_its_place() {
        let half = Vec3::new(0.5, 0.25, 0.0);
        let mut particles = block(-half, half, 0);
        // These wait somewhere else.
        particles.extend(block(Vec3::splat(0.7), Vec3::splat(0.9), 255));
        let pixels = draw::<D2>(&FRONT, &particles, &[]);
        let filled = pixels.iter().filter(|p| p[0] < 0.6).count();
        // Half a square unit, at 48 pixels for each unit.
        assert!((1100..=1200).contains(&filled), "{filled} pixels");
        let middle = at(&pixels, 48, 48);
        assert!(
            middle[0] < middle[1] && middle[1] < middle[2],
            "{middle:?} isn't blue"
        );
        assert_near(at(&pixels, 48, 70), [1.0; 3], 0.01);
        assert_near(at(&pixels, 86, 10), [1.0; 3], 0.01);
    }

    #[test]
    fn things_cover_a_flat_liquid() {
        let half = Vec3::new(0.5, 0.5, 0.0);
        let thing = slab(Vec3::new(0.25, 0.0, 0.0), Vec3::new(0.1, 0.9, 0.0));
        let pixels = draw::<D2>(&FRONT, &block(-half, half, 0), &[thing]);
        // Darker inside of the border.
        let inside = thing.colour.map(|c| 0.32 * c);
        assert_near(at(&pixels, 60, 48), inside, 0.01);
        assert_near(at(&pixels, 60, 8), inside, 0.01);
        assert!(at(&pixels, 40, 48)[2] > 0.3);
    }

    /// What is left of white light behind a block, seen straight.
    fn behind(particles: &[(Vec3, u32)], things: &[Solid]) -> [f32; 3] {
        at(&draw::<D3>(&AHEAD, particles, things), 48, 48)
    }

    fn deep(from: f32, to: f32, label: u32) -> Vec<(Vec3, u32)> {
        block(Vec3::new(-0.5, -0.5, from), Vec3::new(0.5, 0.5, to), label)
    }

    #[test]
    fn light_loses_colour_on_its_way() {
        for (thick, label) in [(1.0, 0), (0.5, 0), (0.5, 1)] {
            let got = behind(&deep(-thick / 2.0, thick / 2.0, label), &[]);
            let left = COLOURS[label as usize].map(|c| libm::powf(c, thick));
            // The surface sends back 2 %.
            assert_near(got, left, 0.04);
        }
        // Through both, one after the other.
        let both = [deep(-0.5, 0.0, 0), deep(0.0, 0.5, 1)].concat();
        let left = std::array::from_fn(|i| libm::sqrtf(COLOURS[0][i] * COLOURS[1][i]));
        assert_near(behind(&both, &[]), left, 0.04);
    }

    #[test]
    fn only_liquid_in_front_of_a_thing_counts() {
        let wall = [slab(Vec3::ZERO, Vec3::new(0.8, 0.8, 0.05))];
        let bare = behind(&[(Vec3::ZERO, 255)], &wall);
        let front = deep(0.1, 0.6, 0);
        let one = behind(&front, &wall);
        let left: [f32; 3] = std::array::from_fn(|i| bare[i] * libm::sqrtf(COLOURS[0][i]));
        // The liquid takes some of the sun too.
        assert!(one[0] < left[0] + 0.03 && one[0] > 0.3 * left[0], "{one:?}");
        let back = deep(-0.6, -0.1, 1);
        assert_near(behind(&back, &wall), bare, 0.01);
        assert_near(behind(&[front, back].concat(), &wall), one, 0.01);
    }

    #[test]
    fn a_deep_liquid_has_the_right_outline() {
        let half = Vec3::splat(0.5);
        let pixels = draw::<D3>(&AHEAD, &block(-half, half, 0), &[]);
        let filled = pixels.iter().filter(|p| p[0] < 0.7).count();
        // The front is 5.5 away, where the picture is 1.66 wide: 58 pixels.
        assert!((3100..=3550).contains(&filled), "{filled} pixels");
        assert_near(at(&pixels, 4, 48), [1.0; 3], 0.01);
        assert_near(at(&pixels, 48, 4), [1.0; 3], 0.01);
        assert_eq!(pixels, draw::<D3>(&AHEAD, &block(-half, half, 0), &[]));
    }
}
