//! Drawing smoke, fire and flows in a box in space, straight from the GPU buffers of a grid.
//!
//! Light comes from a sun, from the sky and from the fire itself. Smoke takes it away and scatters
//! it. The way from the sun is followed for every cell. Light that was scattered more than once
//! is only roughly right, and the smoke doesn't hide a fire from what it shines on.

use bytemuck::{Pod, Zeroable};
use ferron_core::glam::{Vec3, Vec4Swizzles as _};
use ferron_gpu::GpuContext;
use wgpu::util::DeviceExt as _;

use crate::agx::AgxPresentPass;
use crate::camera::{Camera, Picture};
use crate::flow::{
    KELVIN, LIGHT, USUAL_FIRE, draw_whole, fitting, four, group, light_texture, whole_picture,
};
use crate::maps::{Map, around_light, glowing, rising};

/// Parts of the box along each axis whose fires count as one light.
const PARTS: u64 = 8;

/// What to show.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VolumeLook {
    /// Smoke and fuel in linear sRGB colours of their own. A smoke of 1 lets 1/e of the light
    /// through after a length of `1 / thickness`. It glows by its heat, `flame` times as bright as
    /// something black does; 0 for none.
    ///
    /// Needs smoke, heat, fuel and one more number for each cell.
    Smoke {
        colours: [[f32; 3]; 2],
        thickness: f32,
        flame: f32,
    },
    /// Heat, from cold in blue to hot in red. What is in between can't be seen.
    ///
    /// Needs the same numbers.
    Heat { cold: f32, hot: f32, thickness: f32 },
    /// Eddies that turn faster than `weakest`, in radians in a unit of time, in colours for how
    /// fast the flow is there, up to `fastest`.
    ///
    /// Needs a velocity and one more number for each cell.
    Eddies {
        weakest: f32,
        fastest: f32,
        thickness: f32,
    },
}

/// The grid to show. Its lowest corner is at zero, and its cells come along x first.
#[derive(Clone, Copy, Debug)]
pub struct VolumeGrid<'a> {
    /// How many cells there are along each axis.
    pub cells: [u32; 3],
    /// Their size in the world.
    pub cell_size: f32,
    /// Four `f32` for each cell. The [`VolumeLook`] says what they are.
    pub values: &'a wgpu::Buffer,
}

/// Something solid: a box with round edges, a capsule if only one of the numbers in `half` isn't
/// 0, or a ball if all of them are. `Thing` in `smoke.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Thing {
    /// Its middle.
    pub place: [f32; 3],
    /// Radius of its edges, on top of `half`.
    pub round: f32,
    /// Half of its size along its own axes.
    pub half: [f32; 3],
    /// Not used.
    pub _pad: f32,
    /// A unit quaternion, with the real part last.
    pub turn: [f32; 4],
    /// Linear sRGB.
    pub colour: [f32; 3],
    /// Not used.
    pub _pad2: f32,
}

const _: () = assert!(size_of::<Thing>() == 64);

/// What the world around the box looks like. All colours are linear sRGB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumeStyle {
    /// What to show.
    pub look: VolumeLook,
    /// The colour behind everything.
    pub background: [f32; 3],
    /// The way to the sun, of any length, and how bright white things are that face it.
    pub sun: (Vec3, f32),
    /// The light from everywhere else.
    pub sky: [f32; 3],
    /// Height of a floor that goes on into the distance, and how far apart the lines on it are.
    pub floor: Option<[f32; 2]>,
    /// How bright the edges of the box are, from 0.
    pub edges: f32,
    /// Everything is this much brighter.
    pub exposure: f32,
}

/// `Scene` in `smoke.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    eye: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    ahead: [f32; 4],
    cells: [u32; 4],
    sun: [f32; 4],
    sky: [f32; 4],
    background: [f32; 4],
    colours: [[f32; 4]; 2],
    range: [f32; 2],
    thickness: f32,
    flame: f32,
    kelvin: [f32; 2],
    cell_size: f32,
    pixel: f32,
    floor: [f32; 2],
    edges: f32,
    things: u32,
}

const _: () = assert!(size_of::<Uniform>() == 208);
const _: () = assert!(std::mem::offset_of!(Uniform, range) == 160);

/// What the first passes work out for every cell, or for every eighth one.
struct Shown {
    cells: [u32; 3],
    medium: wgpu::TextureView,
    tint: wgpu::TextureView,
    light: wgpu::TextureView,
}

/// Draws smoke, fire and flows in a box. It covers all of the picture.
pub struct VolumeRenderer {
    fill: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    shine: wgpu::ComputePipeline,
    see: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    colours: wgpu::Buffer,
    /// Which of the maps is in there.
    holds: Option<usize>,
    maps: [Map; 3],
    glows: wgpu::Buffer,
    sampler: wgpu::Sampler,
    present: AgxPresentPass,
    shown: Option<Shown>,
    light: Option<wgpu::Texture>,
}

impl VolumeRenderer {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let source = include_str!("shaders/smoke.wgsl");
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("volume.wgsl"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let buffer = |label, size: u64, usage| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        Self {
            fill: gpu.compute_pipeline(source, "fill"),
            gather: gpu.compute_pipeline(source, "gather"),
            shine: gpu.compute_pipeline(source, "shine"),
            see: whole_picture(gpu, &shader, "corner", "see", LIGHT),
            uniform: buffer(
                "volume-uniform",
                size_of::<Uniform>() as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            colours: buffer("volume-colours", size_of::<Map>() as u64, storage),
            holds: None,
            maps: [
                glowing(f64::from(KELVIN[1]), USUAL_FIRE),
                around_light(),
                rising(),
            ],
            glows: buffer("volume-glows", PARTS * PARTS * PARTS * 32, storage),
            sampler: gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("volume"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            present: AgxPresentPass::new(gpu, format),
            shown: None,
            light: None,
        }
    }

    /// Record a picture, with solid things in it.
    #[expect(clippy::too_many_arguments, reason = "each says something else")]
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        camera: &Camera,
        grid: VolumeGrid<'_>,
        style: &VolumeStyle,
        things: &[Thing],
    ) {
        let Picture {
            view,
            width,
            height,
        } = target;
        let mut uniform = Uniform::seen_from(camera, width, height);
        let [x, y, z] = grid.cells;
        let look;
        (look, uniform.range, uniform.thickness) = match style.look {
            VolumeLook::Smoke { thickness, .. } => (0, [0.0, 1.0], thickness),
            VolumeLook::Heat {
                cold,
                hot,
                thickness,
            } => (1, [cold, hot], thickness),
            VolumeLook::Eddies {
                weakest,
                fastest,
                thickness,
            } => (2, [weakest, fastest], thickness),
        };
        if let VolumeLook::Smoke { colours, flame, .. } = style.look {
            uniform.colours = colours.map(four);
            uniform.flame = flame;
        }
        let (sun, strength) = style.sun;
        uniform.cells = [x, y, z, look];
        uniform.sun = sun.normalize_or(Vec3::Y).extend(strength).to_array();
        uniform.sky = four(style.sky);
        uniform.background = four(style.background);
        uniform.kelvin = KELVIN;
        uniform.cell_size = grid.cell_size;
        uniform.floor = style.floor.unwrap_or_default();
        uniform.edges = style.edges;
        uniform.things = things.len() as u32;
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        let map = look as usize;
        if self.holds != Some(map) {
            gpu.record_write(encoder, &self.colours, &self.maps[map]);
            self.holds = Some(map);
        }
        let none = [Thing::zeroed()];
        let things = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("volume-things"),
                contents: bytemuck::cast_slice(if things.is_empty() { &none } else { things }),
                usage: wgpu::BufferUsages::STORAGE,
            });
        if self
            .shown
            .as_ref()
            .is_none_or(|shown| shown.cells != grid.cells)
        {
            let texture = |label, cells| {
                let usage =
                    wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
                light_texture(gpu, label, cells, usage).create_view(&Default::default())
            };
            self.shown = Some(Shown {
                cells: grid.cells,
                medium: texture("volume-medium", grid.cells),
                tint: texture("volume-tint", grid.cells),
                light: texture("volume-light", halved(grid.cells)),
            });
        }
        let Some(shown) = &self.shown else {
            return;
        };
        let [medium, tint, light] =
            [&shown.medium, &shown.tint, &shown.light].map(wgpu::BindingResource::TextureView);
        let sampler = wgpu::BindingResource::Sampler(&self.sampler);
        let [uniform, map, things, glows, values] = [
            &self.uniform,
            &self.colours,
            &things,
            &self.glows,
            grid.values,
        ]
        .map(wgpu::Buffer::as_entire_binding);
        let fill = [
            (0, uniform.clone()),
            (1, values),
            (2, map),
            (6, medium.clone()),
            (7, tint.clone()),
        ];
        let gather = [
            (0, uniform.clone()),
            (4, glows.clone()),
            (9, medium.clone()),
        ];
        let shine = [
            (0, uniform.clone()),
            (3, things.clone()),
            (5, glows.clone()),
            (8, light.clone()),
            (9, medium.clone()),
            (12, sampler.clone()),
        ];
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for (pipeline, entries, [x, y, z]) in [
                (&self.fill, &fill[..], grid.cells.map(|n| n.div_ceil(4))),
                (&self.gather, &gather[..], [2; 3]),
                (
                    &self.shine,
                    &shine[..],
                    halved(grid.cells).map(|n| n.div_ceil(4)),
                ),
            ] {
                pass.set_pipeline(pipeline);
                let layout = pipeline.get_bind_group_layout(0);
                pass.set_bind_group(0, &group(gpu, &layout, entries), &[]);
                pass.dispatch_workgroups(x, y, z);
            }
        }
        let see = group(
            gpu,
            &self.see.get_bind_group_layout(0),
            &[
                (0, uniform),
                (3, things),
                (5, glows),
                (9, medium),
                (10, tint),
                (11, light),
                (12, sampler),
            ],
        );
        let light = fitting(&mut self.light, gpu, width, height);
        draw_whole(encoder, &self.see, &see, &light, "volume");
        let light = self.present.create_bind_group(gpu, &light);
        self.present
            .encode(gpu, encoder, &light, view, style.exposure, None);
    }
}

impl Uniform {
    /// The rays of a camera.
    fn seen_from(camera: &Camera, width: u32, height: u32) -> Self {
        let back = camera.view().inverse();
        let (half, deep) = match *camera {
            Camera::Flat { height, .. } => (height / 2.0, 0.0),
            Camera::Orbit { fov, .. } => (libm::tanf(fov / 2.0), 1.0),
        };
        let across = half * width as f32 / height as f32;
        let mut eye = back.w_axis.xyz();
        if let Camera::Flat { .. } = camera {
            // From in front of everything.
            eye.z = 1e3;
        }
        Self {
            eye: eye.extend(deep).to_array(),
            right: (back.x_axis * across).to_array(),
            up: (back.y_axis * half).to_array(),
            ahead: (-back.z_axis).to_array(),
            pixel: 2.0 * half / height as f32,
            ..Zeroable::zeroed()
        }
    }
}

/// Light is worked out for half as many cells along each axis.
fn halved(cells: [u32; 3]) -> [u32; 3] {
    cells.map(|n| n.div_ceil(2).max(2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::tests::{SIZE, picture, storage};

    const CELLS: u32 = 16;

    /// Look along -z at a box of 16 cells along each axis and a size of 4, whose middle is in the
    /// middle of the picture.
    fn draw(
        style: &VolumeStyle,
        things: &[Thing],
        cell: impl Fn(Vec3) -> [f32; 4],
    ) -> Vec<[u8; 4]> {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let values: Vec<f32> = (0..CELLS * CELLS * CELLS)
            .flat_map(|i| {
                let at = [i % CELLS, i / CELLS % CELLS, i / CELLS / CELLS];
                cell((Vec3::from_array(at.map(|x| x as f32)) + 0.5) * 0.25)
            })
            .collect();
        let values = storage(&gpu, &values);
        picture(&gpu, |encoder, to, format| {
            VolumeRenderer::new(&gpu, format).encode(
                &gpu,
                encoder,
                to,
                &Camera::Orbit {
                    target: Vec3::splat(2.0),
                    distance: 12.0,
                    azimuth: 0.0,
                    elevation: 0.0,
                    fov: 0.5,
                },
                VolumeGrid {
                    cells: [CELLS; 3],
                    cell_size: 0.25,
                    values: &values,
                },
                style,
                things,
            );
        })
    }

    fn style(thickness: f32, flame: f32) -> VolumeStyle {
        VolumeStyle {
            look: VolumeLook::Smoke {
                colours: [[1.0; 3], [1.0, 0.1, 0.1]],
                thickness,
                flame,
            },
            background: [0.0, 0.0, 1.0],
            sun: (Vec3::X, 1.0),
            sky: [0.0; 3],
            floor: None,
            edges: 0.0,
            exposure: 1.0,
        }
    }

    /// The pixel `x` to the right of the middle and `y` above it, from -1 to 1.
    fn at(pixels: &[[u8; 4]], x: f32, y: f32) -> [u8; 4] {
        let half = SIZE as f32 / 2.0;
        pixels[(half - y * half) as usize * SIZE as usize + (half + x * half) as usize]
    }

    #[test]
    fn light_comes_from_the_side_of_the_sun() {
        let pixels = draw(&style(1.5, 0.0), &[], |p| {
            let inside = p.distance(Vec3::splat(2.0)) < 1.3;
            [f32::from(u8::from(inside)), 0.0, 0.0, 0.0]
        });
        let [left, right] = [-0.25, 0.25].map(|x| at(&pixels, x, 0.0));
        println!("{left:?} {right:?}");
        assert!(right[0] > left[0] + 30, "{left:?} {right:?}");
        // The sky next to it is as it is without smoke.
        let clean = draw(&style(1.5, 0.0), &[], |_| [0.0; 4]);
        assert_eq!(at(&pixels, 0.9, 0.0), at(&clean, 0.0, 0.0));
    }

    #[test]
    fn thick_smoke_takes_light_away_by_beers_law() {
        // Black smoke in front of something bright: a sky, seen through a box 4 deep.
        let mut look = style(0.25, 0.0);
        look.look = VolumeLook::Smoke {
            colours: [[0.0; 3]; 2],
            thickness: 0.25,
            flame: 0.0,
        };
        look.background = [0.3; 3];
        let smoky = at(&draw(&look, &[], |_| [1.0, 0.0, 0.0, 0.0]), 0.0, 0.0);
        look.background = [0.3 * libm::expf(-1.0); 3];
        let clean = at(&draw(&look, &[], |_| [0.0; 4]), 0.0, 0.0);
        println!("{smoky:?} {clean:?}");
        assert!(smoky[0].abs_diff(clean[0]) <= 1, "{smoky:?} {clean:?}");
    }

    #[test]
    fn fire_glows_and_lights_what_is_near() {
        let mut look = style(0.4, 1.0);
        look.sun.1 = 0.0;
        look.background = [0.0; 3];
        let ball = |x: f32| Thing {
            place: [x, 2.0, 2.0],
            round: 0.4,
            half: [0.0; 3],
            _pad: 0.0,
            turn: [0.0, 0.0, 0.0, 1.0],
            colour: [0.8; 3],
            _pad2: 0.0,
        };
        // A hot ball of soot in the middle, and a solid one at each side.
        let hot = |p: Vec3| {
            let part = f32::from(u8::from(p.distance(Vec3::splat(2.0)) < 0.5));
            [part, 5.0 * part, 0.0, 0.0]
        };
        let pixels = draw(&look, &[ball(3.4), ball(0.6)], hot);
        let fire = at(&pixels, 0.0, 0.0);
        println!("fire {fire:?}");
        assert!(fire[0] > 150 && fire[0] > fire[2] + 40, "{fire:?}");
        // Their inner sides are lit, and their outer ones aren't.
        for side in [-1.0, 1.0] {
            let [inner, outer] = [0.36, 0.55].map(|x| at(&pixels, side * x, 0.0));
            println!("{inner:?} {outer:?}");
            assert!(inner[0] > outer[0] + 25, "{inner:?} {outer:?}");
        }
        // Half as hot, there is nothing to see.
        let dark = draw(&look, &[], |p| hot(p).map(|x| x.min(1.0)));
        assert!(at(&dark, 0.0, 0.0)[0] < 8);
    }

    #[test]
    fn things_hide_smoke_and_cast_shadows() {
        let mut look = style(0.5, 0.0);
        look.background = [0.0; 3];
        look.sun = (Vec3::Y, 1.0);
        look.floor = Some([0.0, 0.0]);
        // A plate over the left half.
        let plate = Thing {
            place: [1.0, 3.0, 2.0],
            round: 0.05,
            half: [0.95, 0.05, 1.9],
            _pad: 0.0,
            turn: [0.0, 0.0, 0.0, 1.0],
            colour: [0.9, 0.0, 0.0],
            _pad2: 0.0,
        };
        let pixels = draw(&look, &[plate], |_| [1.0, 0.0, 0.0, 0.0]);
        let below = [-0.3, 0.3].map(|x| at(&pixels, x, -0.3));
        println!("{below:?}");
        assert!(below[1][0] > below[0][0] + 30, "{below:?}");
        let red = pixels.iter().filter(|p| p[0] > 40 && p[0] / 3 > p[1]);
        assert!(red.count() > 20);
    }

    #[test]
    fn eddies_show_and_walls_do_not() {
        let mut look = style(0.0, 0.0);
        look.background = [0.0; 3];
        look.sky = [1.0; 3];
        look.look = VolumeLook::Eddies {
            weakest: 0.5,
            fastest: 2.0,
            thickness: 4.0,
        };
        // Air that turns around z in the middle. Its edge doesn't move.
        let pixels = draw(&look, &[], |p| {
            let off = p - Vec3::splat(2.0);
            let speed = 2.0 * libm::expf(-off.truncate().length_squared());
            [-off.y * speed, off.x * speed, 0.0, 0.0]
        });
        let middle = at(&pixels, 0.0, 0.0);
        println!("{middle:?}");
        assert!(middle[2] > 60, "{middle:?}");
        // Air that only shears.
        let pixels = draw(&look, &[], |p| [4.0 * p.y, 0.0, 0.0, 0.0]);
        assert!(at(&pixels, 0.0, 0.0)[..3].iter().all(|&part| part < 8));
    }
}
