//! From light to what someone sees.

use std::f64::consts::PI;

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, GpuError, Later};

use crate::{Bands, daylight};

/// Most sizes on which light spreads in the eye.
const LEVELS: usize = 8;
/// The glare holds its light as a part of this, as in `sight.wgsl`.
const GLARE: f32 = 256.0;
/// Bins for brightness, three sums for colours, and how many pixels move, as in `sight.wgsl`.
const COUNTS: u64 = 132;

/// How someone sees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SightKind {
    /// The luminance in cd/m² that looks white. `None` for an eye that gets used to what it sees.
    pub white: Option<f32>,
    /// The colour of light that looks white. `None` for an eye that gets used to it, for the most part.
    pub tint: Option<Bands>,
    /// How many seconds that takes when it gets brighter, and when it gets darker. Our eyes take a second or
    /// two for bright light, but up to half an hour for the night: few want to wait that long.
    pub seconds: [f32; 2],
    /// How much light spreads in the eye, over what is usual: lamps at night have a glow around them.
    pub glare: f32,
    /// Whether colours fade in the dark, as they do for us below a few cd/m².
    pub night: bool,
}

impl Default for SightKind {
    fn default() -> Self {
        Self {
            white: None,
            tint: None,
            seconds: [0.4, 1.2],
            glare: 1.0,
            night: true,
        }
    }
}

/// What comes into an eye, for [`Sight::encode`].
#[derive(Clone, Copy, Debug)]
pub struct Look<'a> {
    /// What [`Live`](crate::Live), [`Reference`](crate::Reference) or a denoiser made: CIE X, Y and Z, each 1
    /// for white light with 1 cd/m².
    pub light: &'a wgpu::Texture,
    /// The light before a denoiser, in any number of pixels, if that has made `light`. Denoisers hold no more
    /// than 65,504 cd/m², and the Sun and the wires in bulbs are much brighter. With this, all of their light
    /// spreads in the eye.
    pub uncut: Option<&'a wgpu::Texture>,
    /// Where each pixel was in the picture before ([`Live::motion`](crate::Live::motion)), in any number of pixels.
    /// With it, the glare of what rests is that of the last tenth of a second, which is about as long as an eye sums
    /// light in the dark. That of what `uncut` adds is from up to a second where nothing moves. Without it, a lamp that a
    /// curved mirror shows in much less than a pixel flashes: only few pictures meet it.
    pub motion: Option<&'a wgpu::Texture>,
    /// The same for what panes mirror ([`Live::mirrored_motion`](crate::Live::mirrored_motion)), in as many pixels as
    /// `motion`, and which part of the light that is. Without it, a lamp whose image glides over a pane leaves a trail
    /// on it.
    pub mirrored_motion: Option<&'a wgpu::Texture>,
    /// The colour of matte surfaces ([`Live::diffuse`](crate::Live::diffuse)), in any number of pixels, with 0 in
    /// the last part for what moves by itself and 1 for all else. With it, the eye gets used to the colour of the
    /// light that falls on things, and lamps that move leave no trail. Without it, a lawn looks grey after a while.
    pub matte: Option<&'a wgpu::Texture>,
    /// The angle that fits in the picture from top to bottom in radians.
    pub fov: f32,
    /// Seconds since the picture before, or 0 to draw the same one again.
    pub dt: f32,
}

/// `Sight` in `sight.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Settings {
    size: [u32; 2],
    canvas: [u32; 2],
    seconds: [f32; 2],
    dt: f32,
    white: f32,
    tint: [f32; 4],
    day: [f32; 4],
    night: f32,
    fresh: u32,
    frame: u32,
    levels: u32,
    glare: [f32; LEVELS],
}

const _: () = assert!(size_of::<Settings>() == 112);

/// The light that spreads in the eye.
struct Glow {
    /// Pixels of the light it is for.
    of: [u32; 2],
    /// All levels, for this picture and for the one before if that is of use.
    spread: Vec<wgpu::Texture>,
    /// What of the finest level is the light that panes mirror, and what a denoiser has cut off, for the same pictures.
    mirrored: Vec<wgpu::Texture>,
    cut: Vec<wgpu::Texture>,
    /// All levels but the finest together.
    joined: wgpu::Texture,
}

/// Makes the picture for a screen from the light that comes into an eye.
///
/// It gets used to how bright it is and to the colour of the light, as we do: a lit room at night looks as
/// bright as a garden in the Sun, which has a thousand times as much light. Lamps that are brighter than a
/// screen can be get the glow around them that they have in an eye.
pub struct Sight {
    kind: SightKind,
    fresh: bool,
    frame: u32,
    settings: wgpu::Buffer,
    counts: wgpu::Buffer,
    used: wgpu::Buffer,
    measures: wgpu::BindGroupLayout,
    makes: wgpu::BindGroupLayout,
    shows: [wgpu::BindGroupLayout; 2],
    count: wgpu::ComputePipeline,
    adapt: wgpu::ComputePipeline,
    begin: wgpu::ComputePipeline,
    shrink: wgpu::ComputePipeline,
    join: wgpu::ComputePipeline,
    show: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    glow: Option<Glow>,
    /// A single white pixel.
    blank: wgpu::Texture,
    later: Later<f32>,
    white: Option<f32>,
}

/// How much of the light from a point the eye of someone of 30 years with brown eyes scatters into an angle in
/// degrees, for each steradian: the equation of the CIE (Vos and van den Berg 1999).
fn scattered(degrees: f64) -> f64 {
    const AGE: f64 = 30.0;
    const PIGMENT: f64 = 0.5;
    let old = (AGE / 70.0) * (AGE / 70.0) * (AGE / 70.0) * (AGE / 70.0);
    let over = |scale: f64| 1.0 + (degrees / scale) * (degrees / scale);
    let sharp = |scale: f64| 1.0 / (over(scale) * libm::sqrt(over(scale)));
    (1.0 - 0.08 * old) * (9.2e6 * sharp(0.0046) + 1.5e5 * sharp(0.045))
        + (1.0 + 1.6 * old)
            * (400.0 / over(0.1)
                + 3e-8 * degrees * degrees
                + PIGMENT * (1300.0 * sharp(0.1) + 0.8 / libm::sqrt(over(0.1))))
        + 2.5e-3 * PIGMENT
}

/// The part of the light that is scattered between two angles in degrees.
fn part_between(from: f64, to: f64) -> f64 {
    // The angle grows by the same factor in each step.
    const STEPS: u32 = 64;
    let factor = libm::pow(to / from, 1.0 / f64::from(STEPS));
    let mut sum = 0.0;
    let mut near = from;
    for _ in 0..STEPS {
        let far = near * factor;
        let middle = libm::sqrt(near * far);
        let ring = 2.0 * PI * (libm::cos(near.to_radians()) - libm::cos(far.to_radians()));
        sum += ring * scattered(middle);
        near = far;
    }
    sum
}

/// Pixels of a level of the glare.
fn level_size(size: [u32; 2], level: usize) -> [u32; 2] {
    size.map(|side| (side >> (level + 1)).max(1))
}

impl Sight {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, kind: SightKind, format: wgpu::TextureFormat) -> Self {
        use wgpu::{BufferBindingType, ShaderStages};
        let buffer = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let picture = |binding, visibility, filterable| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sampler = |visibility| wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let into = wgpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba16Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            gpu.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("sight"),
                    entries,
                })
        };
        let (compute, fragment) = (ShaderStages::COMPUTE, ShaderStages::FRAGMENT);
        let write = BufferBindingType::Storage { read_only: false };
        let measures = layout(&[
            buffer(0, compute, BufferBindingType::Uniform),
            picture(1, compute, false),
            buffer(2, compute, write),
            buffer(3, compute, write),
            picture(7, compute, false),
            picture(9, compute, false),
        ]);
        let makes = layout(&[
            buffer(0, compute, BufferBindingType::Uniform),
            picture(1, compute, false),
            buffer(3, compute, write),
            sampler(compute),
            into,
            picture(6, compute, true),
            picture(7, compute, false),
            picture(8, compute, false),
            picture(9, compute, false),
            picture(10, compute, true),
            picture(11, compute, false),
            wgpu::BindGroupLayoutEntry {
                binding: 12,
                ..into
            },
            picture(13, compute, true),
            wgpu::BindGroupLayoutEntry {
                binding: 14,
                ..into
            },
            picture(15, compute, true),
        ]);
        let shows = [
            layout(&[
                buffer(0, fragment, BufferBindingType::Uniform),
                picture(1, fragment, false),
                sampler(fragment),
            ]),
            layout(&[
                buffer(0, fragment, BufferBindingType::Storage { read_only: true }),
                picture(1, fragment, true),
                picture(2, fragment, true),
            ]),
        ];
        let module = gpu.shader("sight", include_str!("shaders/sight.wgsl"));
        let pipeline_layout = |groups: &[&wgpu::BindGroupLayout]| {
            let groups: Vec<_> = groups.iter().map(|group| Some(*group)).collect();
            gpu.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("sight"),
                    bind_group_layouts: &groups,
                    immediate_size: 0,
                })
        };
        let step = |layout: &wgpu::BindGroupLayout, entry: &'static str| {
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout(&[layout])),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        let show = gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("sight-show"),
                layout: Some(&pipeline_layout(&[&shows[0], &shows[1]])),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("cover"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("show"),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
        let made = |label, size, usage| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let blank = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sight-blank"),
            size: wgpu::Extent3d::default(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        gpu.queue.write_texture(
            blank.as_image_copy(),
            &[255; 4],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: None,
            },
            blank.size(),
        );
        Self {
            blank,
            kind,
            fresh: true,
            frame: 0,
            settings: made(
                "sight-settings",
                size_of::<Settings>() as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            counts: made("sight-counts", 4 * COUNTS, wgpu::BufferUsages::STORAGE),
            used: made("sight-used", 32, wgpu::BufferUsages::STORAGE),
            count: step(&measures, "count"),
            adapt: step(&measures, "adapt"),
            begin: step(&makes, "begin"),
            shrink: step(&makes, "shrink"),
            join: step(&makes, "join"),
            measures,
            makes,
            shows,
            show,
            sampler: gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("sight"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            glow: None,
            later: Later::new(),
            white: kind.white,
        }
    }

    /// See in another way from now on.
    pub fn set_kind(&mut self, kind: SightKind) {
        self.kind = kind;
    }

    /// Get used to the next picture at once, after a cut.
    pub fn cut(&mut self) {
        self.fresh = true;
    }

    /// The luminance in cd/m² that looks white now, as far as the program knows: the graphics card says it a
    /// few pictures later. `None` before the first one. One over it is the `exposure` of
    /// [`Live::encode`](crate::Live::encode).
    ///
    /// Call this once for each picture. If it is `patient`, it waits for the last picture, so that every run
    /// does the same.
    ///
    /// # Errors
    ///
    /// If the device is lost.
    pub fn white(&mut self, gpu: &GpuContext, patient: bool) -> Result<Option<f32>, GpuError> {
        if let Some(used) = self.later.take(gpu, patient)? {
            self.white = Some(used[0]);
        }
        Ok(self.kind.white.or(self.white))
    }

    /// Record a picture of what someone sees who has this `look`, on a canvas of so many pixels.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        look: Look<'_>,
        (target, canvas): (&wgpu::TextureView, [u32; 2]),
    ) {
        let Look { light, fov, dt, .. } = look;
        let size = [light.width(), light.height()];
        let levels = (1..LEVELS)
            .take_while(|level| level_size(size, *level).into_iter().min() >= Some(4))
            .count()
            + 1;
        let day = Bands::of_light(daylight).to_xyz();
        let as_white = |xyz: [f32; 3], w| {
            let [x, y, z] = xyz.map(|v| v / xyz[1].max(f32::MIN_POSITIVE));
            [x, y, z, w]
        };
        let pixel = f64::from(fov).to_degrees() / f64::from(size[1]);
        let glare = std::array::from_fn(|level| {
            if level >= levels {
                return 0.0;
            }
            // What is sharper than a pixel spreads in the eye of those who look at the screen.
            let wide = pixel * f64::from(2_u32 << level);
            let from = if level == 0 {
                pixel
            } else {
                wide * std::f64::consts::FRAC_1_SQRT_2
            };
            let to = if level + 1 == levels {
                60.0
            } else {
                wide * std::f64::consts::SQRT_2
            };
            if from >= to {
                return 0.0;
            }
            GLARE * self.kind.glare * part_between(from, to) as f32
        });
        let settings = Settings {
            size,
            canvas,
            seconds: self.kind.seconds,
            dt,
            white: self.kind.white.unwrap_or(0.0),
            tint: self
                .kind
                .tint
                .map_or([0.0; 4], |tint| as_white(tint.to_xyz(), 1.0)),
            day: as_white(day, 1.0),
            night: f32::from(u8::from(self.kind.night)),
            fresh: u32::from(self.fresh),
            frame: self.frame,
            levels: levels as u32,
            glare,
        };
        self.fresh = false;
        self.frame = self.frame.wrapping_add(1);
        gpu.record_write(encoder, &self.settings, &[settings]);

        let texture = |[width, height]: [u32; 2], levels: usize| {
            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("sight-glow"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: levels as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let pictures = 1 + usize::from(look.motion.is_some());
        let glow = self.glow.take();
        let mut glow = glow
            .filter(|glow| glow.of == size && glow.spread.len() == pictures)
            .unwrap_or_else(|| {
                let each = |levels| -> Vec<_> {
                    (0..pictures)
                        .map(|_| texture(level_size(size, 0), levels))
                        .collect()
                };
                Glow {
                    of: size,
                    spread: each(levels),
                    mirrored: each(1),
                    cut: each(1),
                    joined: texture(level_size(size, 1), 1),
                }
            });
        glow.spread.reverse();
        glow.mirrored.reverse();
        glow.cut.reverse();
        let spread = &glow.spread[0];
        let steps: Vec<_> = (0..levels as u32)
            .map(|level| {
                spread.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let old = glow.spread.get(1).unwrap_or(&self.blank);
        let [whole, all, old, mirrors, old_mirrored, cut, old_cut] = [
            spread,
            &glow.joined,
            old,
            &glow.mirrored[0],
            glow.mirrored.get(1).unwrap_or(&self.blank),
            &glow.cut[0],
            glow.cut.get(1).unwrap_or(&self.blank),
        ]
        .map(|glow| glow.create_view(&Default::default()));
        let light = light.create_view(&Default::default());
        let matte = look.matte.unwrap_or(&self.blank);
        let matte = matte.create_view(&Default::default());
        let uncut = look.uncut.unwrap_or(&self.blank);
        let uncut = uncut.create_view(&Default::default());
        let motion = look.motion.unwrap_or(&self.blank);
        let mirrored = look.mirrored_motion.unwrap_or(&self.blank);
        let [motion, mirrored] =
            [motion, mirrored].map(|motion| motion.create_view(&Default::default()));
        let group = |layout, entries: &[(u32, wgpu::BindingResource<'_>)]| {
            let entries: Vec<_> = entries
                .iter()
                .map(|(binding, resource)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: resource.clone(),
                })
                .collect();
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sight"),
                layout,
                entries: &entries,
            })
        };
        let picture = wgpu::BindingResource::TextureView;
        let sampler = wgpu::BindingResource::Sampler(&self.sampler);
        let settings = self.settings.as_entire_binding();
        let used = self.used.as_entire_binding();
        let measures = group(
            &self.measures,
            &[
                (0, settings.clone()),
                (1, picture(&light)),
                (2, self.counts.as_entire_binding()),
                (3, used.clone()),
                (7, picture(&matte)),
                (9, picture(&motion)),
            ],
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sight"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &measures, &[]);
        pass.set_pipeline(&self.count);
        pass.dispatch_workgroups(size[0].div_ceil(32), size[1].div_ceil(32), 1);
        pass.set_pipeline(&self.adapt);
        pass.dispatch_workgroups(1, 1, 1);
        let mut make = |pipeline, wider, into, [width, height]: [u32; 2]| {
            let makes = group(
                &self.makes,
                &[
                    (0, settings.clone()),
                    (1, picture(&light)),
                    (3, used.clone()),
                    (4, sampler.clone()),
                    (5, picture(into)),
                    (6, picture(wider)),
                    (7, picture(&matte)),
                    (8, picture(&uncut)),
                    (9, picture(&motion)),
                    (10, picture(&old)),
                    (11, picture(&mirrored)),
                    (12, picture(&mirrors)),
                    (13, picture(&old_mirrored)),
                    (14, picture(&cut)),
                    (15, picture(&old_cut)),
                ],
            );
            pass.set_bind_group(0, &makes, &[]);
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        };
        // The first one doesn't read a wider one, but something else has to be there.
        make(&self.begin, &all, &steps[0], level_size(size, 0));
        for (at, pair) in (1..).zip(steps.windows(2)) {
            make(&self.shrink, &pair[0], &pair[1], level_size(size, at));
        }
        make(&self.join, &whole, &all, level_size(size, 1));
        drop(pass);

        let shows = [
            group(
                &self.shows[0],
                &[(0, settings), (1, picture(&light)), (4, sampler)],
            ),
            group(
                &self.shows[1],
                &[(0, used), (1, picture(&whole)), (2, picture(&all))],
            ),
        ];
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("sight"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.show);
        for (i, group) in (0..).zip(&shows) {
            pass.set_bind_group(i, group, &[]);
        }
        pass.draw(0..3, 0..1);
        drop(pass);
        self.glow = Some(glow);
        self.later.encode(gpu, encoder, &self.used, 0, 1);
    }
}

#[cfg(test)]
mod tests {
    use ferron_gpu::read_rgba8_texture;

    use super::*;

    #[test]
    fn the_eye_scatters_all_light_once() {
        let all = part_between(1e-5, 90.0);
        assert!((all - 1.0).abs() < 0.05, "{all}");
        // Lines of Stiles and Holladay: about 10 / angle² between a degree and 30.
        for degrees in [3.0, 10.0, 25.0] {
            let old = 10.0 / (degrees * degrees);
            let part = scattered(degrees) / old;
            assert!((0.5..1.6).contains(&part), "{degrees}° {part}");
        }
    }

    const SIZE: [u32; 2] = [96, 64];

    fn made(
        gpu: &GpuContext,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> wgpu::Texture {
        gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE[0],
                height: SIZE[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }

    /// A picture with this X, Y and Z in each pixel.
    fn light_of(gpu: &GpuContext, light: impl Fn(u32, u32) -> [f32; 3]) -> wgpu::Texture {
        numbers(gpu, |x, y| {
            let [x, y, z] = light(x, y);
            [x / 0.95047, y, z / 1.08883, 0.0]
        })
    }

    /// The same with four numbers in each pixel.
    fn numbers(gpu: &GpuContext, all: impl Fn(u32, u32) -> [f32; 4]) -> wgpu::Texture {
        let from = made(
            gpu,
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let pixels: Vec<[f32; 4]> = (0..SIZE[0] * SIZE[1])
            .map(|i| all(i % SIZE[0], i / SIZE[0]))
            .collect();
        gpu.queue.write_texture(
            from.as_image_copy(),
            bytemuck::cast_slice(&pixels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(16 * SIZE[0]),
                rows_per_image: None,
            },
            from.size(),
        );
        from
    }

    /// What a picture of light looks like after so many pictures of 0.1 s.
    fn seen(
        gpu: &GpuContext,
        sight: &mut Sight,
        light: impl Fn(u32, u32) -> [f32; 3],
        pictures: u32,
    ) -> Vec<[u8; 4]> {
        let light = light_of(gpu, light);
        let look = Look {
            light: &light,
            uncut: None,
            motion: None,
            mirrored_motion: None,
            matte: None,
            fov: 1.0,
            dt: 0.1,
        };
        see(gpu, sight, look, pictures)
    }

    fn see(gpu: &GpuContext, sight: &mut Sight, look: Look<'_>, pictures: u32) -> Vec<[u8; 4]> {
        let to = made(
            gpu,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let view = to.create_view(&Default::default());
        for _ in 0..pictures {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            sight.encode(gpu, &mut encoder, look, (&view, SIZE));
            gpu.queue.submit(Some(encoder.finish()));
            sight.white(gpu, true).expect("the device works");
        }
        let bytes = read_rgba8_texture(gpu, &to, SIZE[0], SIZE[1]).expect("the device works");
        bytes.as_chunks().0.to_vec()
    }

    fn middle(picture: &[[u8; 4]]) -> [u8; 4] {
        picture[(SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) as usize]
    }

    #[test]
    fn eyes_get_used_to_the_light() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let day = Bands::of_light(daylight);
        let grey = |bands: Bands, luminance: f32| {
            let xyz = (bands * (luminance / bands.luminance())).to_xyz();
            move |_, _| xyz
        };
        // Two evenly grey pictures look nearly the same, however bright they are.
        let kind = SightKind {
            night: false,
            ..SightKind::default()
        };
        let mut looks = vec![];
        for luminance in [2_000.0, 20_000.0] {
            let mut sight = Sight::new(&gpu, kind, format);
            looks.push(middle(&seen(&gpu, &mut sight, grey(day, luminance), 1)));
            let white = sight.white(&gpu, true).expect("the device works");
            let white = white.expect("there was a picture");
            assert!((white / luminance - 4.8).abs() < 0.8, "{white}");
        }
        for (a, b) in looks[0].iter().zip(&looks[1]) {
            assert!(a <= b && b - a <= 16, "{looks:?}");
        }
        let [r, g, b, _] = looks[0];
        assert!(r.abs_diff(g) <= 2 && b.abs_diff(g) <= 2, "{looks:?}");

        // Out of a room into the Sun, it is bright at first.
        let mut sight = Sight::new(&gpu, kind, format);
        seen(&gpu, &mut sight, grey(day, 50.0), 1);
        let first = middle(&seen(&gpu, &mut sight, grey(day, 5_000.0), 1));
        let later = middle(&seen(&gpu, &mut sight, grey(day, 5_000.0), 30));
        assert!(first[1] > 230 && later[1] < 150, "{first:?} {later:?}");

        // The light of a bulb is yellow by day, and looks nearly white after a while. If that is what looks
        // white, it is white.
        let bulb = Bands::of_heat(2_700.0);
        let yellow = |[r, _, b, _]: [u8; 4]| i32::from(r) - i32::from(b);
        let fixed = |tint| SightKind {
            tint: Some(tint),
            ..kind
        };
        let mut sight = Sight::new(&gpu, fixed(day), format);
        let by_day = yellow(middle(&seen(&gpu, &mut sight, grey(bulb, 100.0), 1)));
        let mut sight = Sight::new(&gpu, kind, format);
        let used = yellow(middle(&seen(&gpu, &mut sight, grey(bulb, 100.0), 1)));
        let mut sight = Sight::new(&gpu, fixed(bulb), format);
        let white = yellow(middle(&seen(&gpu, &mut sight, grey(bulb, 100.0), 1)));
        assert!(
            by_day > 60 && used < by_day / 2 && used > 5 && white.abs() <= 2,
            "{by_day} {used} {white}"
        );
    }

    #[test]
    fn lamps_glow_and_colours_fade_at_night() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let day = Bands::of_light(daylight).to_xyz();
        // A lamp in the dark.
        let lamp = |x: u32, y: u32| {
            let is_lamp = x.abs_diff(48) < 2 && y.abs_diff(32) < 2;
            day.map(|v| v * if is_lamp { 1e5 } else { 0.01 })
        };
        let near = |glare| {
            let kind = SightKind {
                white: Some(100.0),
                glare,
                ..SightKind::default()
            };
            let mut sight = Sight::new(&gpu, kind, format);
            let picture = seen(&gpu, &mut sight, lamp, 1);
            [54, 64, 90].map(|x| picture[(32 * SIZE[0] + x) as usize][1])
        };
        let (with, without) = (near(1.0), near(0.0));
        assert!(with[0] > with[1] && with[1] > with[2], "{with:?}");
        assert!(without.iter().all(|v| *v < 8), "{without:?}");
        assert!(with[1] > 20, "{with:?}");
        // Red paper by moonlight, and by day.
        let red = |luminance: f32| {
            let bands = Bands::of_srgb([200, 30, 30]) * Bands::of_light(daylight);
            let xyz = (bands * (luminance / bands.luminance())).to_xyz();
            move |_, _| xyz
        };
        let colour = |[r, g, _, _]: [u8; 4]| i32::from(r) - i32::from(g);
        let kind = SightKind {
            tint: Some(Bands::of_light(daylight)),
            ..SightKind::default()
        };
        let looks = [100.0, 1e-3].map(|luminance| {
            let mut sight = Sight::new(&gpu, kind, format);
            colour(middle(&seen(&gpu, &mut sight, red(luminance), 1)))
        });
        assert!(looks[0] > 60 && looks[1].abs() < 12, "{looks:?}");
    }

    /// A denoiser cuts the light of the wire in a bulb, but all of it glows.
    #[test]
    fn light_that_was_cut_glows_as_much() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let warm = Bands::of_heat(2_700.0);
        let warm = (warm * (1.0 / warm.luminance())).to_xyz();
        let bulb = |most: f32| {
            let light = move |x: u32, y: u32| {
                let is_wire = x.abs_diff(48) < 2 && y.abs_diff(32) < 2;
                warm.map(|v| v * if is_wire { most } else { 0.01 })
            };
            light_of(&gpu, light)
        };
        // The brightest of X, Y and Z decides where it is cut.
        let (whole, cut) = (bulb(1e6), bulb(65_504.0 / (warm[0] / 0.95047)));
        let kind = SightKind {
            white: Some(1_000.0),
            tint: Some(Bands::of_heat(2_700.0)),
            ..SightKind::default()
        };
        let looks = [(&whole, None), (&cut, Some(&whole)), (&cut, None)].map(|(light, uncut)| {
            let mut sight = Sight::new(&gpu, kind, wgpu::TextureFormat::Rgba8UnormSrgb);
            let look = Look {
                light,
                uncut,
                motion: None,
                mirrored_motion: None,
                matte: None,
                fov: 1.0,
                dt: 0.1,
            };
            let picture = see(&gpu, &mut sight, look, 1);
            [54, 60, 70].map(|x| picture[(32 * SIZE[0] + x) as usize])
        });
        println!("{looks:?}");
        for (a, b) in looks[0].iter().zip(&looks[1]) {
            assert!(
                a.iter().zip(b).all(|(a, b)| a.abs_diff(*b) <= 3),
                "{looks:?}"
            );
            // For an eye that is used to such light, it is white.
            assert!(a[0].abs_diff(a[2]) <= 6, "{looks:?}");
        }
        assert!(looks[2][0][1] + 40 < looks[0][0][1], "{looks:?}");
    }

    /// A ray that found the Sun by chance is noise. The denoiser has removed it, and it doesn't come back as a glow.
    #[test]
    fn noise_does_not_glow() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        // In a room, and in the Sun, where a white wall is half as bright as what a denoiser holds.
        for (white, wall, cleaned) in [(1_000.0, 100.0, 300.0), (40_000.0, 30_000.0, 35_000.0)] {
            let lit = |spark: f32| {
                let light = move |x: u32, y: u32| {
                    let much = if (x, y) == (48, 32) { spark } else { wall };
                    [0.95047, 1.0, 1.08883].map(|v| v * much)
                };
                light_of(&gpu, light)
            };
            let [noisy, clean] = [1e9, cleaned].map(lit);
            let kind = SightKind {
                white: Some(white),
                ..SightKind::default()
            };
            let [without, with] = [None, Some(&noisy)].map(|uncut| {
                let mut sight = Sight::new(&gpu, kind, wgpu::TextureFormat::Rgba8UnormSrgb);
                let look = Look {
                    light: &clean,
                    uncut,
                    motion: None,
                    mirrored_motion: None,
                    matte: None,
                    fov: 1.0,
                    dt: 0.1,
                };
                let picture = see(&gpu, &mut sight, look, 1);
                [48, 50, 54].map(|x| picture[(32 * SIZE[0] + x) as usize][1])
            });
            println!("{without:?} {with:?}");
            assert_eq!(without, with, "a wall of {wall}");
        }
    }

    /// The glow around a lamp moves with it, and goes away with it.
    #[test]
    fn glows_go_with_their_lamps() {
        const STEP: u32 = 4;
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let motion = light_of(&gpu, |_, _| [-(STEP as f32) * 0.95047, 0.0, 0.0]);
        // The luminance where the lamp was and where it goes.
        let watch = |motion, twice: bool| {
            let kind = SightKind {
                white: Some(1_000.0),
                ..SightKind::default()
            };
            let mut sight = Sight::new(&gpu, kind, wgpu::TextureFormat::Rgba8UnormSrgb);
            let mut picture = Vec::new();
            for at in (20..=60).step_by(STEP as usize) {
                let light = light_of(&gpu, |x, y| {
                    let is_lamp = (at..at + 4).contains(&x) && y.abs_diff(32) < 2;
                    [0.95047, 1.0, 1.08883].map(|v| v * if is_lamp { 1e6 } else { 0.01 })
                });
                for dt in [1.0 / 60.0, 0.0].into_iter().take(1 + usize::from(twice)) {
                    let look = Look {
                        light: &light,
                        uncut: None,
                        motion,
                        mirrored_motion: None,
                        matte: None,
                        fov: 1.0,
                        dt,
                    };
                    picture = see(&gpu, &mut sight, look, 1);
                }
            }
            [44, 52, 72, 80].map(|x| i32::from(picture[(32 * SIZE[0] + x) as usize][1]))
        };
        let right = watch(None, false);
        assert!(right[1] > 20, "{right:?}");
        for twice in [false, true] {
            let now = watch(Some(&motion), twice);
            println!("{right:?} {now:?}");
            for (now, right) in now.iter().zip(right) {
                assert!((now - right).abs() <= 12, "{now} instead of {right}");
            }
        }
    }

    /// A lamp that moves through the picture leaves no trail: neither one that moves by itself nor one that seems to,
    /// because it is nearer than what is behind it. A denoiser has blurred its edge. At first nothing moves, so there is
    /// something to remember.
    #[test]
    fn lamps_that_move_leave_no_trail() {
        const STEP: u32 = 8;
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let watch = |knows_motion: bool, rests: bool, depth: f32| {
            let kind = SightKind {
                white: Some(1_000.0),
                ..SightKind::default()
            };
            let mut sight = Sight::new(&gpu, kind, wgpu::TextureFormat::Rgba8UnormSrgb);
            let mut picture = Vec::new();
            for (at, step) in [(20, 0); 6]
                .into_iter()
                .chain((28..=68).step_by(STEP as usize).map(|at| (at, STEP)))
            {
                let is_lamp = |x: u32, y: u32| x.abs_diff(at) < 5 && y.abs_diff(32) < 5;
                let light = light_of(&gpu, |x, y| {
                    let is_seen = x.abs_diff(at) < 6 && y.abs_diff(32) < 6;
                    [0.95047, 1.0, 1.08883].map(|v| v * if is_seen { 1e5 } else { 0.01 })
                });
                let motion = numbers(&gpu, |x, y| match is_lamp(x, y) {
                    true => [-(step as f32), 0.0, depth, 0.0],
                    false => [0.0, 0.0, 8.0, 0.0],
                });
                let matte = numbers(&gpu, |x, y| {
                    [0.0, 0.0, 0.0, f32::from(u8::from(rests || !is_lamp(x, y)))]
                });
                let look = Look {
                    light: &light,
                    uncut: None,
                    motion: knows_motion.then_some(&motion),
                    mirrored_motion: None,
                    matte: Some(&matte),
                    fov: 1.0,
                    dt: 1.0 / 60.0,
                };
                picture = see(&gpu, &mut sight, look, 1);
            }
            (0..SIZE[0])
                .map(|x| i32::from(picture[(32 * SIZE[0] + x) as usize][1]))
                .collect::<Vec<_>>()
        };
        let right = watch(false, true, 8.0);
        for (rests, depth) in [(false, 8.0), (true, 2.0)] {
            let now = watch(true, rests, depth);
            let most = now.iter().zip(&right).map(|(a, b)| (a - b).abs()).max();
            assert!(most <= Some(4), "{now:?} instead of {right:?}");
        }
        // The lamp glows.
        assert!(right[58] > 40, "{right:?}");
    }

    /// The image of a lamp that glides over a pane leaves no trail on it, and neither does a lamp behind a pane that
    /// mirrors something else. Both glow as much as without any memory.
    #[test]
    fn lamps_leave_no_trail_on_panes() {
        const STEP: u32 = 6;
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        // How far the thing in the pane and the image on it move in each picture, and which part of the light is the image.
        // Or nothing, to forget all light at once.
        let watch = |moves: Option<[f32; 3]>| {
            let kind = SightKind {
                white: Some(1_000.0),
                ..SightKind::default()
            };
            let mut sight = Sight::new(&gpu, kind, wgpu::TextureFormat::Rgba8UnormSrgb);
            let motions = moves.map(|[behind, image, part]| {
                [[-behind, 0.0, 8.0, 0.0], [-image, 0.0, part, 0.0]]
                    .map(|moves| numbers(&gpu, |_, _| moves))
            });
            let [motion, mirrored_motion] = [0, 1].map(|i| motions.as_ref().map(|all| &all[i]));
            let mut picture = Vec::new();
            for at in (20..=68).step_by(STEP as usize) {
                let light = light_of(&gpu, |x, y| {
                    let is_lamp = x.abs_diff(at) < 6 && y.abs_diff(32) < 6;
                    [0.95047, 1.0, 1.08883].map(|v| v * if is_lamp { 1e5 } else { 0.01 })
                });
                let look = Look {
                    light: &light,
                    uncut: None,
                    motion,
                    mirrored_motion,
                    matte: None,
                    fov: 1.0,
                    dt: 1.0 / 60.0,
                };
                picture = see(&gpu, &mut sight, look, 1);
            }
            (0..SIZE[0])
                .map(|x| i32::from(picture[(32 * SIZE[0] + x) as usize][1]))
                .collect::<Vec<_>>()
        };
        let right = watch(None);
        let off = |moves| {
            let now = watch(Some(moves));
            let all = now.iter().zip(&right).map(|(a, b)| (a - b).abs());
            all.max().expect("the picture has pixels")
        };
        let step = STEP as f32;
        let [mirrored, behind, unknown] =
            [[0.0, step, 1.0], [step, 0.0, 0.0], [0.0, 0.0, 0.0]].map(off);
        println!("mirrored {mirrored}, behind {behind}, without its motion {unknown}");
        assert!(mirrored <= 4 && behind <= 4, "{mirrored} {behind}");
        assert!(unknown > 60, "{unknown}");
    }

    /// Only some looks go back from a pane, so now and then nobody knows that a lamp there is an image. It glows all the
    /// same.
    #[test]
    fn images_glow_while_nobody_finds_them() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let light = light_of(&gpu, |x, y| {
            let is_lamp = x.abs_diff(48) < 6 && y.abs_diff(32) < 6;
            [0.95047, 1.0, 1.08883].map(|v| v * if is_lamp { 1e5 } else { 0.01 })
        });
        let motion = numbers(&gpu, |_, _| [0.0, 0.0, 8.0, 0.0]);
        let images = [1.0, 0.0].map(|part| numbers(&gpu, |_, _| [0.0, 0.0, part, 0.0]));
        let kind = SightKind {
            white: Some(1_000.0),
            ..SightKind::default()
        };
        let mut sight = Sight::new(&gpu, kind, wgpu::TextureFormat::Rgba8UnormSrgb);
        let glows: Vec<u8> = (0..12)
            .map(|picture| {
                let look = Look {
                    light: &light,
                    uncut: None,
                    motion: Some(&motion),
                    mirrored_motion: Some(&images[usize::from(picture % 3 > 0)]),
                    matte: None,
                    fov: 1.0,
                    dt: 1.0 / 60.0,
                };
                see(&gpu, &mut sight, look, 1)[(32 * SIZE[0] + 58) as usize][1]
            })
            .collect();
        println!("{glows:?}");
        assert!(glows[0] > 40, "{glows:?}");
        assert!(
            glows.iter().all(|glow| glow.abs_diff(glows[0]) <= 2),
            "{glows:?}"
        );
    }

    /// A lamp that a curved mirror shows in every fifth picture glows a fifth as bright all the time.
    #[test]
    fn light_seen_by_chance_glows_without_flashes() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let lamp = |luminance: f32| {
            let light = move |x: u32, y: u32| {
                let is_lamp = x.abs_diff(48) < 2 && y.abs_diff(32) < 2;
                [0.95047, 1.0, 1.08883].map(|v| v * if is_lamp { luminance } else { 0.01 })
            };
            light_of(&gpu, light)
        };
        let [dark, bright, mean] = [0.01, 5e7, 1e7].map(lamp);
        let still = light_of(&gpu, |_, _| [0.0; 3]);
        // How bright it is next to the lamp, in the last pictures.
        let watch = |lights: &[&wgpu::Texture], motion| {
            let kind = SightKind {
                white: Some(1_000.0),
                ..SightKind::default()
            };
            let mut sight = Sight::new(&gpu, kind, wgpu::TextureFormat::Rgba8UnormSrgb);
            let glows: Vec<i32> = (0..40)
                .map(|picture| {
                    let look = Look {
                        light: lights[picture % lights.len()],
                        uncut: None,
                        motion,
                        mirrored_motion: None,
                        matte: None,
                        fov: 1.0,
                        dt: 1.0 / 60.0,
                    };
                    let picture = see(&gpu, &mut sight, look, 1);
                    i32::from(picture[(32 * SIZE[0] + 60) as usize][1])
                })
                .collect();
            glows[35..].to_vec()
        };
        let steady = watch(&[&mean], Some(&still))[0];
        assert_eq!(steady, watch(&[&mean], None)[0]);
        let by_chance = [&bright, &dark, &dark, &dark, &dark];
        let [before, now] = [None, Some(&still)].map(|motion| watch(&by_chance, motion));
        println!("{steady} {before:?} {now:?}");
        assert!(before[0] > steady + 20 && before[4] < 10, "{before:?}");
        for glow in now {
            assert!((glow - steady).abs() <= 15, "{glow} instead of {steady}");
        }
    }

    /// The wire in a bulb is thinner than a pixel, so each picture finds it in none of them or in up to three. Its glow stays
    /// as it is as long as nothing moves, and is gone soon after the lamp goes out.
    #[test]
    fn the_wire_of_a_bulb_glows_without_flicker() {
        const WHITE: f32 = 1_000.0;
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        // What a denoiser shows of it, and what it gets, with the wire in so many pixels.
        let bulb = |luminance: f32, wire: u32| {
            light_of(&gpu, |x, y| {
                let is_lamp = x.abs_diff(48) < 2 && y.abs_diff(32) < 2;
                let is_wire = y == 32 && (47..47 + wire).contains(&x);
                let all = if is_wire { 2e7 } else { luminance };
                [0.95047, 1.0, 1.08883].map(|v| v * if is_lamp { all } else { 0.01 })
            })
        };
        let shown = [0.01, 6e4].map(|luminance| bulb(luminance, 0));
        let found = [0, 1, 2, 3].map(|wire| bulb(6e4, wire));
        let still = light_of(&gpu, |_, _| [0.0; 3]);
        let kind = SightKind {
            white: Some(WHITE),
            ..SightKind::default()
        };
        let mut sight = Sight::new(&gpu, kind, wgpu::TextureFormat::Rgba8UnormSrgb);
        // In how many pixels it was in the pictures of a mirror in a room, one after the other.
        const WIRE: [usize; 32] = [
            0, 1, 1, 2, 1, 1, 0, 3, 0, 0, 0, 0, 1, 1, 1, 2, 0, 1, 3, 1, 2, 1, 0, 3, 1, 0, 2, 2, 1,
            1, 1, 2,
        ];
        let glows: Vec<i32> = (0..180)
            .map(|picture| {
                let is_on = picture < 160;
                let look = Look {
                    light: &shown[usize::from(is_on)],
                    uncut: Some(if is_on {
                        &found[WIRE[picture % 32]]
                    } else {
                        &shown[0]
                    }),
                    motion: Some(&still),
                    mirrored_motion: None,
                    matte: None,
                    fov: 1.0,
                    dt: 1.0 / 60.0,
                };
                i32::from(see(&gpu, &mut sight, look, 1)[(32 * SIZE[0] + 60) as usize][1])
            })
            .collect();
        println!("{glows:?}");
        let calm = &glows[96..160];
        let [least, most] = [calm.iter().min(), calm.iter().max()].map(|glow| *glow.expect("64"));
        let step = calm.windows(2).map(|two| two[0].abs_diff(two[1])).max();
        assert!(
            least > 40 && most - least <= 6 && step <= Some(2),
            "{calm:?}"
        );
        // After a third of a second.
        assert!(glows[179] < 16, "{:?}", &glows[160..]);
    }
}
