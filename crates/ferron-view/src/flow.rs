//! Drawing flows and smoke in a flat world, straight from the GPU buffers of a grid.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::GpuContext;

use crate::agx::AgxPresentPass;
use crate::camera::{Camera, Picture};
use crate::maps::{Map, around_dark, around_light, embers, glowing, rising};

/// Light adds up here before it is turned into the colours of a screen.
pub(crate) const LIGHT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Heat in kelvin: what 0 is, and the hottest that has a colour of its own.
pub(crate) const KELVIN: [f32; 2] = [293.0, 3300.0];

/// Something black of this many kelvin glows as bright as white.
pub(crate) const USUAL_FIRE: f64 = 1750.0;

/// What to show.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FlowLook {
    /// How fast it is, up to `most`.
    Speed { most: f32 },
    /// How fast it turns, up to `most` radians in a unit of time times 2: blue is clockwise, and
    /// orange the other way.
    Swirl { most: f32 },
    /// Pressure, from `-most` to `most`.
    Pressure { most: f32 },
    /// Heat, from cold in blue to hot in red.
    Heat { cold: f32, hot: f32 },
    /// Heat, from black to white.
    Embers { cold: f32, hot: f32 },
    /// Smoke and fuel as two dyes in linear sRGB colours. An amount of 1 hides the ground.
    Dye { colours: [[f32; 3]; 2] },
    /// Smoke and fuel in linear sRGB colours of their own, with the light that gets to them. A
    /// smoke of 1 lets 1/e of the light through after a length of `1 / thickness`. It glows by its
    /// heat, `flame` times as bright as something black does; 0 for none.
    Smoke {
        colours: [[f32; 3]; 2],
        thickness: f32,
        flame: f32,
    },
}

/// The grid to show. Its lower left corner is at zero, and its cells come along x first.
#[derive(Clone, Copy, Debug)]
pub struct FlowGrid<'a> {
    /// How many cells there are along both axes.
    pub cells: [u32; 2],
    /// Their size in the world.
    pub cell_size: f32,
    /// Velocity and pressure: three `f32` for each cell.
    pub flow: Option<&'a wgpu::Buffer>,
    /// Smoke, heat, fuel and one more number: a `vec4<f32>` for each cell.
    pub stuff: Option<&'a wgpu::Buffer>,
    /// The distance to the closest surface of something solid: an `f32` for each cell, negative
    /// inside of it.
    pub distances: Option<&'a wgpu::Buffer>,
    /// Dust that goes with the flow, and how many grains there are: a place, an age, a velocity and
    /// one more number for each, all of 32 bits. Not with [`FlowLook::Smoke`].
    pub dust: Option<(&'a wgpu::Buffer, u32)>,
}

/// What a picture looks like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowStyle {
    /// What to show.
    pub look: FlowLook,
    /// How strong the streaks are that show where the flow goes, from 0 to 1. Not with
    /// [`FlowLook::Smoke`].
    pub streaks: f32,
    /// How far the streaks have moved, in lengths of a streak.
    pub phase: f32,
    /// Linear sRGB colour around the grid.
    pub background: [f32; 3],
    /// And of what is solid.
    pub solid: [f32; 3],
    /// And of dust, whose trail shows where it was for this long.
    pub dust: ([f32; 3], f32),
}

/// `Flow` in `flow.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    middle: [f32; 2],
    half: [f32; 2],
    cells: [u32; 2],
    cell_size: f32,
    look: u32,
    range: [f32; 2],
    thickness: f32,
    flame: f32,
    colours: [[f32; 4]; 2],
    background: [f32; 4],
    solid: [f32; 4],
    kelvin: [f32; 2],
    streaks: f32,
    phase: f32,
    pixel: f32,
    has_flow: u32,
    has_stuff: u32,
    has_distances: u32,
    dust: [f32; 4],
}

const _: () = assert!(size_of::<Uniform>() == 160);
const _: () = assert!(std::mem::offset_of!(Uniform, colours) == 48);
const _: () = assert!(std::mem::offset_of!(Uniform, kelvin) == 112);

/// What the first passes work out for every cell.
struct Shown {
    cells: [u32; 2],
    /// The numbers to show, what is around, and light.
    textures: [wgpu::TextureView; 3],
}

/// Draws flat flows. It covers all of the picture.
pub struct FlowRenderer {
    gather: wgpu::ComputePipeline,
    shade: wgpu::ComputePipeline,
    map: wgpu::RenderPipeline,
    smoke: wgpu::RenderPipeline,
    dust: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    colours: wgpu::Buffer,
    /// Which of the maps is in there.
    holds: Option<usize>,
    maps: [Map; 5],
    sampler: wgpu::Sampler,
    /// For grids that lack a buffer.
    nothing: wgpu::Buffer,
    present: AgxPresentPass,
    shown: Option<Shown>,
    light: Option<wgpu::Texture>,
}

impl FlowRenderer {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let source = include_str!("shaders/flow.wgsl");
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("flow.wgsl"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let whole = |fragment, format: wgpu::TextureFormat| {
            pipeline(gpu, &shader, "corner", fragment, format.into())
        };
        let buffer = |label, size: usize, usage| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            gather: gpu.compute_pipeline(source, "gather"),
            shade: gpu.compute_pipeline(source, "shade"),
            map: whole("fill_map", format),
            smoke: whole("fill_smoke", LIGHT),
            dust: pipeline(
                gpu,
                &shader,
                "dust_corner",
                "fill_dust",
                wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                },
            ),
            uniform: buffer(
                "flow-uniform",
                size_of::<Uniform>(),
                wgpu::BufferUsages::UNIFORM,
            ),
            colours: buffer(
                "flow-colours",
                size_of::<Map>(),
                wgpu::BufferUsages::STORAGE,
            ),
            holds: None,
            maps: [
                rising(),
                around_dark(),
                around_light(),
                embers(),
                glowing(f64::from(KELVIN[1]), USUAL_FIRE),
            ],
            sampler: gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("flow"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            nothing: buffer("flow-nothing", 16, wgpu::BufferUsages::STORAGE),
            present: AgxPresentPass::new(gpu, format),
            shown: None,
            light: None,
        }
    }

    /// Record a picture. The camera has to be a flat one.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        camera: &Camera,
        grid: FlowGrid<'_>,
        style: &FlowStyle,
    ) {
        let Picture {
            view,
            width,
            height,
        } = target;
        let Camera::Flat {
            centre,
            height: shown,
        } = *camera
        else {
            return;
        };
        let mut uniform = Uniform {
            middle: centre.to_array(),
            half: [shown * width as f32 / height as f32 / 2.0, shown / 2.0],
            cells: grid.cells,
            cell_size: grid.cell_size,
            kelvin: KELVIN,
            background: four(style.background),
            solid: four(style.solid),
            streaks: style.streaks,
            phase: style.phase,
            pixel: shown / height as f32,
            has_flow: u32::from(grid.flow.is_some()),
            has_stuff: u32::from(grid.stuff.is_some()),
            has_distances: u32::from(grid.distances.is_some()),
            range: [0.0, 1.0],
            dust: {
                let ([r, g, b], trail) = style.dust;
                [r, g, b, trail]
            },
            ..Zeroable::zeroed()
        };
        let map;
        (uniform.look, map, uniform.range) = match style.look {
            FlowLook::Speed { most } => (0, 0, [0.0, most]),
            FlowLook::Swirl { most } => (1, 1, [-most, most]),
            FlowLook::Pressure { most } => (2, 2, [-most, most]),
            FlowLook::Heat { cold, hot } => (3, 2, [cold, hot]),
            FlowLook::Embers { cold, hot } => (3, 3, [cold, hot]),
            FlowLook::Smoke { .. } => (4, 4, [0.0, 1.0]),
            FlowLook::Dye { .. } => (5, 0, [0.0, 1.0]),
        };
        if let FlowLook::Dye { colours } = style.look {
            uniform.colours = colours.map(four);
        }
        if let FlowLook::Smoke {
            colours,
            thickness,
            flame,
        } = style.look
        {
            uniform.colours = colours.map(four);
            (uniform.thickness, uniform.flame) = (thickness, flame);
        }
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        if self.holds != Some(map) {
            gpu.record_write(encoder, &self.colours, &self.maps[map]);
            self.holds = Some(map);
        }
        if self
            .shown
            .as_ref()
            .is_none_or(|shown| shown.cells != grid.cells)
        {
            let usage = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
            let [x, y] = grid.cells;
            self.shown = Some(Shown {
                cells: grid.cells,
                textures: ["flow-shown", "flow-around", "flow-light"].map(|label| {
                    light_texture(gpu, label, [x, y, 1], usage).create_view(&Default::default())
                }),
            });
        }
        let Some(Shown { textures, .. }) = &self.shown else {
            return;
        };
        let [amounts, around, shadow] = textures.each_ref().map(wgpu::BindingResource::TextureView);
        let [flow, stuff, distances] = [grid.flow, grid.stuff, grid.distances]
            .map(|buffer| buffer.unwrap_or(&self.nothing).as_entire_binding());
        let sampler = wgpu::BindingResource::Sampler(&self.sampler);
        let uniform = self.uniform.as_entire_binding();
        let dust = grid.dust.map(|(grains, count)| {
            let layout = self.dust.get_bind_group_layout(0);
            let entries = [(0, uniform.clone()), (12, grains.as_entire_binding())];
            (group(gpu, &layout, &entries), count)
        });
        let map = self.colours.as_entire_binding();
        let gather = group(
            gpu,
            &self.gather.get_bind_group_layout(0),
            &[
                (0, uniform.clone()),
                (1, flow),
                (2, stuff),
                (3, distances),
                (4, amounts.clone()),
                (5, around.clone()),
            ],
        );
        let groups = grid.cells.map(|cells| cells.div_ceil(8));
        let smoke = matches!(style.look, FlowLook::Smoke { .. });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.gather);
            pass.set_bind_group(0, &gather, &[]);
            pass.dispatch_workgroups(groups[0], groups[1], 1);
            if smoke {
                let shade = group(
                    gpu,
                    &self.shade.get_bind_group_layout(0),
                    &[
                        (0, uniform.clone()),
                        (6, amounts.clone()),
                        (7, around.clone()),
                        (8, sampler.clone()),
                        (10, shadow.clone()),
                    ],
                );
                pass.set_pipeline(&self.shade);
                pass.set_bind_group(0, &shade, &[]);
                pass.dispatch_workgroups(groups[0], groups[1], 1);
            }
        }
        let mut entries = vec![
            (0, uniform),
            (6, amounts),
            (7, around),
            (8, sampler),
            (9, map),
        ];
        if !smoke {
            let layout = self.map.get_bind_group_layout(0);
            let map = group(gpu, &layout, &entries);
            let mut pass = draw_whole(encoder, &self.map, &map, view, "flow");
            if let Some((dust, count)) = dust {
                pass.set_pipeline(&self.dust);
                pass.set_bind_group(0, &dust, &[]);
                pass.draw(0..4, 0..count);
            }
            return;
        }
        entries.push((11, shadow));
        let light = fitting(&mut self.light, gpu, width, height);
        let layout = self.smoke.get_bind_group_layout(0);
        draw_whole(
            encoder,
            &self.smoke,
            &group(gpu, &layout, &entries),
            &light,
            "flat-smoke",
        );
        let light = self.present.create_bind_group(gpu, &light);
        self.present.encode(gpu, encoder, &light, view, 1.0, None);
    }
}

/// A colour with a fourth part that isn't used.
pub(crate) fn four([r, g, b]: [f32; 3]) -> [f32; 4] {
    [r, g, b, 1.0]
}

/// A pipeline whose vertex shader needs nothing but numbers.
pub(crate) fn pipeline(
    gpu: &GpuContext,
    shader: &wgpu::ShaderModule,
    vertex: &str,
    fragment: &str,
    target: wgpu::ColorTargetState,
) -> wgpu::RenderPipeline {
    gpu.device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(fragment),
            layout: None,
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(vertex),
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
                module: shader,
                entry_point: Some(fragment),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(target)],
            }),
            multiview_mask: None,
            cache: None,
        })
}

/// Cover a picture. More can be drawn on top.
pub(crate) fn draw_whole<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    pipeline: &wgpu::RenderPipeline,
    group: &wgpu::BindGroup,
    view: &wgpu::TextureView,
    label: &str,
) -> wgpu::RenderPass<'a> {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..3, 0..1);
    pass
}

/// Bind buffers, textures and samplers.
pub(crate) fn group(
    gpu: &GpuContext,
    layout: &wgpu::BindGroupLayout,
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
        label: None,
        layout,
        entries: &entries,
    })
}

/// A texture of light, flat if it is only one deep.
pub(crate) fn light_texture(
    gpu: &GpuContext,
    label: &str,
    [width, height, depth]: [u32; 3],
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: depth,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: if depth > 1 {
            wgpu::TextureDimension::D3
        } else {
            wgpu::TextureDimension::D2
        },
        format: LIGHT,
        usage,
        view_formats: &[],
    })
}

/// A texture for the light of a picture, a new one if the size of the picture has changed.
pub(crate) fn fitting(
    kept: &mut Option<wgpu::Texture>,
    gpu: &GpuContext,
    width: u32,
    height: u32,
) -> wgpu::TextureView {
    if let Some(texture) = &*kept
        && (texture.width(), texture.height()) != (width, height)
    {
        *kept = None;
    }
    kept.get_or_insert_with(|| {
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        light_texture(gpu, "light", [width, height, 1], usage)
    })
    .create_view(&Default::default())
}

#[cfg(test)]
pub(crate) mod tests {
    use ferron_core::glam::Vec2;
    use ferron_gpu::read_rgba8_texture;
    use wgpu::util::DeviceExt as _;

    use super::*;

    pub(crate) const SIZE: u32 = 64;

    /// Record a small square picture and read its pixels, from the top left on.
    pub(crate) fn picture(
        gpu: &GpuContext,
        draw: impl FnOnce(&mut wgpu::CommandEncoder, Picture<'_>, wgpu::TextureFormat),
    ) -> Vec<[u8; 4]> {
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
        let view = target.create_view(&Default::default());
        let to = Picture {
            view: &view,
            width: SIZE,
            height: SIZE,
        };
        draw(&mut encoder, to, target.format());
        gpu.queue.submit(Some(encoder.finish()));
        read_rgba8_texture(gpu, &target, SIZE, SIZE)
            .expect("read the picture")
            .as_chunks()
            .0
            .to_vec()
    }

    pub(crate) fn storage(gpu: &GpuContext, values: &[f32]) -> wgpu::Buffer {
        gpu.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(values),
                usage: wgpu::BufferUsages::STORAGE,
            })
    }

    const CELLS: u32 = 32;

    /// Draw a grid of 32 x 32 cells of size 0.25 that fills the middle of the picture, with 6 pixels
    /// around it. `cell` gives velocity and pressure, stuff, and a distance.
    fn draw(style: &FlowStyle, cell: impl Fn(Vec2) -> ([f32; 3], [f32; 4], f32)) -> Vec<[u8; 4]> {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let (mut flow, mut stuff, mut distances) = (vec![], vec![], vec![]);
        for i in 0..CELLS * CELLS {
            let at = (Vec2::new((i % CELLS) as f32, (i / CELLS) as f32) + 0.5) * 0.25;
            let (a, b, c) = cell(at);
            flow.extend(a);
            stuff.extend(b);
            distances.push(c);
        }
        let [flow, stuff, distances] =
            [flow, stuff, distances].map(|values| storage(&gpu, &values));
        picture(&gpu, |encoder, to, format| {
            FlowRenderer::new(&gpu, format).encode(
                &gpu,
                encoder,
                to,
                &Camera::Flat {
                    centre: Vec2::splat(4.0),
                    height: 9.846_154,
                },
                FlowGrid {
                    cells: [CELLS; 2],
                    cell_size: 0.25,
                    flow: Some(&flow),
                    stuff: Some(&stuff),
                    distances: Some(&distances),
                    dust: None,
                },
                style,
            );
        })
    }

    fn style(look: FlowLook) -> FlowStyle {
        FlowStyle {
            look,
            streaks: 0.0,
            phase: 0.0,
            background: [0.0, 0.0, 1.0],
            solid: [0.0, 0.2, 0.0],
            dust: ([1.0; 3], 0.5),
        }
    }

    /// The pixel over a place in the world.
    fn at(pixels: &[[u8; 4]], x: f32, y: f32) -> [u8; 4] {
        let scale = SIZE as f32 / 9.846_154;
        let (column, row) = (32.0 + (x - 4.0) * scale, 32.0 - (y - 4.0) * scale);
        pixels[row as usize * SIZE as usize + column as usize]
    }

    #[test]
    fn swirls_show_which_way_they_turn() {
        // The left half turns to the left, and the right half to the right.
        let pixels = draw(&style(FlowLook::Swirl { most: 1.0 }), |p| {
            let off = (p.x - 4.0).abs();
            ([0.0, 4.0 - off, 0.0], [0.0; 4], 1.0)
        });
        let [left, right] = [2.0, 6.0].map(|x| at(&pixels, x, 4.0));
        assert!(left[0] > 200 && left[2] < left[0], "{left:?}");
        assert!(right[2] > 200 && right[0] < right[2], "{right:?}");
        assert_eq!(pixels[0], [0, 0, 255, 255]);
    }

    #[test]
    fn colours_come_from_the_map() {
        let map = rising();
        let shown = |linear: f32| {
            let part = if linear <= 0.003_130_8 {
                12.92 * linear
            } else {
                1.055 * libm::powf(linear, 1.0 / 2.4) - 0.055
            };
            255.0 * part
        };
        let pixels = draw(&style(FlowLook::Speed { most: 5.0 }), |_| {
            ([3.0, -4.0, 0.0], [0.0; 4], 1.0)
        });
        for (part, wanted) in at(&pixels, 4.0, 4.0).iter().zip(&map[255][..3]) {
            assert!((f32::from(*part) - shown(*wanted)).abs() < 1.0);
        }
        // Half of the way, and something solid at the right.
        let pixels = draw(&style(FlowLook::Speed { most: 10.0 }), |p| {
            ([3.0, -4.0, 0.0], [0.0; 4], 6.0 - p.x)
        });
        let half: Vec<f32> = (0..3)
            .map(|i| shown(0.5 * (map[127][i] + map[128][i])))
            .collect();
        for (part, wanted) in at(&pixels, 3.0, 5.0).iter().zip(half) {
            assert!((f32::from(*part) - wanted).abs() < 1.0);
        }
        let [r, g, b, _] = at(&pixels, 7.0, 4.0);
        assert!(g > 100 && r == 0 && b == 0);
    }

    #[test]
    fn dyes_mix() {
        let look = FlowLook::Dye {
            colours: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        };
        let pixels = draw(&style(look), |p| {
            let part = f32::from(u8::from(p.x > 4.0));
            ([0.0; 3], [1.0 - 0.5 * part, 9.0, 0.5 * part, 0.0], 1.0)
        });
        assert_eq!(at(&pixels, 2.0, 4.0), [255, 0, 0, 255]);
        // Half of the light is 187.5 of 255 on a screen.
        let [r, g, b, _] = at(&pixels, 6.0, 4.0);
        assert!(r.abs_diff(188) <= 1 && g.abs_diff(188) <= 1 && b == 0);
    }

    #[test]
    fn streaks_lie_along_the_flow() {
        let mut look = style(FlowLook::Speed { most: 1.0 });
        look.streaks = 1.0;
        // Up and to the right.
        let pixels = draw(&look, |_| ([0.5, 0.5, 0.0], [0.0; 4], 1.0));
        let (mut along, mut across) = (0, 0);
        for y in 12..52 {
            for x in 12..52 {
                let grey = |x: usize, y: usize| i32::from(pixels[y * SIZE as usize + x][1]);
                along += (grey(x + 1, y - 1) - grey(x - 1, y + 1)).abs();
                across += (grey(x + 1, y + 1) - grey(x - 1, y - 1)).abs();
            }
        }
        println!("{along} along, {across} across");
        assert!(2 * along < across, "{along} along, {across} across");
    }

    #[test]
    fn dust_leaves_a_trail_behind_it() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let nothing = storage(&gpu, &[0.0; 3 * 16]);
        // One that has gone from 2 to 4 at a height of 6, and one that is still to come.
        let grain = |x: f32, y: f32, age: f32| [x, y, 0.0, age, 4.0, 0.0, 0.0, 0.0];
        let grains = storage(
            &gpu,
            &[grain(4.0, 6.0, 2.0), grain(4.0, 2.0, -1.0)].concat(),
        );
        let pixels = picture(&gpu, |encoder, to, format| {
            FlowRenderer::new(&gpu, format).encode(
                &gpu,
                encoder,
                to,
                &Camera::Flat {
                    centre: Vec2::splat(4.0),
                    height: 9.846_154,
                },
                FlowGrid {
                    cells: [4; 2],
                    cell_size: 2.0,
                    flow: Some(&nothing),
                    stuff: None,
                    distances: None,
                    dust: Some((&grains, 2)),
                },
                &style(FlowLook::Speed { most: 1.0 }),
            );
        });
        let bright = |x: f32, y: f32| at(&pixels, x, y)[0] > 80;
        assert!(bright(2.3, 6.0) && bright(3.8, 6.0));
        assert!(!bright(1.5, 6.0) && !bright(4.6, 6.0) && !bright(3.0, 5.0) && !bright(3.8, 2.0));
    }

    #[test]
    fn smoke_hides_what_is_behind_it_and_hot_smoke_glows() {
        let look = |flame| {
            style(FlowLook::Smoke {
                colours: [[0.8; 3], [0.8, 0.1, 0.1]],
                thickness: 2.0,
                flame,
            })
        };
        // Clean air, smoke, fuel and hot smoke.
        let cell = |p: Vec2| {
            let stuff = [
                [0.0, 5.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.3, 5.0, 0.0, 0.0],
            ];
            ([0.0; 3], stuff[(p.x / 2.0) as usize], 1.0)
        };
        for (flame, glows) in [(0.0, false), (1.0, true)] {
            let pixels = draw(&look(flame), cell);
            let [clean, smoke, fuel, hot] = [1.0, 3.0, 5.0, 7.0].map(|x| at(&pixels, x, 6.0));
            println!("{clean:?} {smoke:?} {fuel:?} {hot:?}");
            assert!(clean[2] > 200 && clean[0] < clean[2]);
            assert!(smoke[0] > 90 && smoke[0].abs_diff(smoke[1]) < 12);
            assert!(fuel[0] > 90 && fuel[0] > 2 * fuel[1]);
            assert_eq!(hot[0] > 200, glows, "{hot:?}");
        }
    }
}
