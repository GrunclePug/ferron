//! Haze with a shape, on a grid. Where it is hot enough, it shines.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::GpuContext;
use ferron_view::spectrum::integrate_blackbody_xyz;
use glam::{Affine3A, Vec3, Vec4};

use crate::haze::HazeRow;
use crate::{Bands, Haze, LightError};

/// Haze with a shape: smoke that rises, a cloud of dust, or steam. A grid says how much of it is where. There can be
/// fog everywhere at the same time, which is something else: [`World::set_haze`].
///
/// [`World::set_haze`]: crate::World::set_haze
#[derive(Clone, Debug, PartialEq)]
pub struct Smoke {
    /// What it is made of. [`Haze::soot`] is for fire. Its height doesn't matter.
    pub kind: Haze,
    /// Where its box is: this brings the cube from 0 to 1 there.
    pub place: Affine3A,
    /// How many cells it has along each side.
    pub cells: [u32; 3],
    /// How much is in each cell, as a multiple of what `kind` says: first along X, then Y, and then Z. If this is
    /// empty, a buffer on the graphics card has it: [`Stage::pour_smoke`].
    ///
    /// [`Stage::pour_smoke`]: crate::Stage::pour_smoke
    pub much: Vec<f32>,
    /// How hot each cell is in kelvins, or nothing if none is hot enough to shine. Smoke gives off as much light as
    /// a black body times the part that it would take from light on its way: that makes it a fire. A candle has 1,900
    /// K, and a camp fire up to 1,500 K.
    pub heat: Vec<f32>,
    /// About as much as the thickest cells have. Light in smoke that is thicker is less sharp.
    pub most: f32,
}

impl Smoke {
    /// Smoke in a box that isn't turned, from its lowest corner, whose cells are cubes with sides of `size`
    /// metres.
    pub fn new(kind: Haze, corner: Vec3, size: f32, cells: [u32; 3], much: Vec<f32>) -> Self {
        let sides = size * Vec3::from(cells.map(|n| n as f32));
        Self {
            kind,
            place: Affine3A::from_scale_rotation_translation(sides, glam::Quat::IDENTITY, corner),
            cells,
            most: much.iter().fold(0.0, |most: f32, v| most.max(*v)),
            much,
            heat: vec![],
        }
    }

    /// How many cells there are.
    pub fn count(&self) -> usize {
        self.cells.iter().map(|n| *n as usize).product()
    }

    /// A ball around the box.
    pub(crate) fn ball(&self) -> (Vec3, f32) {
        let half = self.place.matrix3 * 0.5;
        let middle = self.place.transform_point3(Vec3::splat(0.5));
        let corner = |x: f32, y: f32| (half * glam::Vec3A::new(x, y, 1.0)).length();
        let radius = corner(1.0, 1.0)
            .max(corner(-1.0, 1.0))
            .max(corner(1.0, -1.0))
            .max(corner(-1.0, -1.0));
        (middle, radius)
    }

    /// What the graphics card gets, with that of its kind.
    pub(crate) fn row(&self, kind: HazeRow) -> SmokeRow {
        let cells = Vec3::from(self.cells.map(|n| n as f32));
        let into = Affine3A::from_scale(cells) * self.place.inverse();
        let half = halves(self.cells);
        let volume = self.place.matrix3.determinant().abs() / half.iter().product::<u32>() as f32;
        let [x, y, z] = [
            into.matrix3.row(0),
            into.matrix3.row(1),
            into.matrix3.row(2),
        ];
        SmokeRow {
            out: [kind.soft, kind.out],
            keeps: [kind.soft_keeps, kind.keeps],
            lobes: [kind.soft_lobes, kind.lobes],
            means: kind.soft_means,
            rest: kind.soft_rest,
            x: Vec3::from(x).extend(into.translation.x),
            y: Vec3::from(y).extend(into.translation.y),
            z: Vec3::from(z).extend(into.translation.z),
            cells,
            most: match self.most {
                _ if kind.on == 0 => 0.0,
                most if most.is_finite() => most.max(1e-6),
                _ => 1.0,
            },
            half,
            volume,
        }
    }

    fn check(&self, gpu: &GpuContext) -> Result<(), LightError> {
        let wrong = |what: String| Err(LightError::Smoke(what));
        let most = gpu.device.limits().max_texture_dimension_3d;
        if self.cells.iter().any(|n| *n == 0 || *n > most) {
            return wrong(format!("{:?} cells aren't from 1 to {most}", self.cells));
        }
        if !self.much.is_empty() && self.much.len() != self.count() {
            return wrong(format!(
                "{} values are not enough or too many for {} cells",
                self.much.len(),
                self.count()
            ));
        }
        if !self.heat.is_empty() && self.heat.len() != self.much.len() {
            return wrong(format!(
                "{} cells have a temperature, and {} have smoke",
                self.heat.len(),
                self.much.len()
            ));
        }
        let turned = self.place.matrix3.determinant();
        if !turned.is_finite() || turned == 0.0 || !self.place.translation.is_finite() {
            return wrong("its box is flat, or not a place".to_owned());
        }
        Ok(())
    }
}

/// The smoke in `World` in `world.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct SmokeRow {
    /// The parts of light that it takes away on a metre, those of that which go on elsewhere, and where to: if light
    /// that nearly goes straight on counts as if it did, and exactly.
    pub out: [Bands; 2],
    pub keeps: [Bands; 2],
    pub lobes: [[f32; 4]; 2],
    /// For the first ones, `soft_means` and `soft_rest` of [`HazeRow`].
    pub means: [f32; 4],
    pub rest: [f32; 4],
    /// From the world to cells, as rows.
    pub x: Vec4,
    pub y: Vec4,
    pub z: Vec4,
    pub cells: Vec3,
    /// 0 if there is none.
    pub most: f32,
    /// How many cells there are at half the size.
    pub half: [u32; 3],
    /// Cubic metres in one of those.
    pub volume: f32,
}

/// How a buffer on the graphics card holds smoke: for [`Stage::pour_smoke`].
///
/// [`Stage::pour_smoke`]: crate::Stage::pour_smoke
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cells {
    /// How many numbers (`f32`) each cell has. The first one says how much smoke is in it.
    pub stride: u32,
    /// Which number says how hot it is, counted from 0, if there is one.
    pub heat: Option<u32>,
    /// The temperature in kelvins where that number is 0, and by how much 1 is hotter.
    pub kelvins: [f32; 2],
    /// Whether the first number is smoke for each kilogram of air, of which less fits into a cell if it is hot.
    pub by_mass: bool,
}

impl Cells {
    /// Cells of so many numbers, of which only the first one counts.
    pub fn cold(stride: u32) -> Self {
        Self {
            stride,
            heat: None,
            kelvins: [293.0, 1.0],
            by_mass: false,
        }
    }
}

/// Places of the table [`Pour::shine`], and how large they are in thousandths of one over a kelvin. The first one is
/// for 10,000 K.
const SHINES: usize = 64;
const SHINE_STEP: f64 = 0.025;
const SHINE_FIRST: f64 = 0.1;

/// `Pour` in `smoke_pour.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Pour {
    cells: [u32; 3],
    stride: u32,
    /// The number of the heat, or [`u32::MAX`].
    heat: u32,
    by_mass: u32,
    kelvins: [f32; 2],
    /// The logarithm of the luminance of black bodies, over one over their temperature.
    shine: [f32; SHINES],
}

/// Rows of [`colours`], and by how much they are apart.
pub(crate) const COLOURS: usize = 32;
const COLOUR_STEP: f64 = 0.05;

/// The colours of black bodies as light of 1 cd/m², over a thousand over their temperature in kelvins, for
/// `fire_colour` in `fire.wgsl`.
pub(crate) fn colours() -> [Bands; COLOURS] {
    std::array::from_fn(|i| Bands::of_heat(1000.0 / (SHINE_FIRST + COLOUR_STEP * i as f64)))
}

/// Numbers in front of the sums of the groups in `fire`, and cells in a group.
const FIRE_HEAD: u32 = 1;
const FIRE_GROUP: u32 = 256;

/// How many cells there are at half the size.
fn halves(cells: [u32; 3]) -> [u32; 3] {
    cells.map(|n| (n / 2).max(1))
}

/// The grid on the graphics card, at full size and at half of it: how much smoke there is, how bright it would be if
/// nothing got through (as `BRIGHT` cd/m² in the shaders), and that times its temperature in thousands of kelvins.
pub(crate) struct Grid {
    cells: [u32; 3],
    view: wgpu::TextureView,
    levels: Vec<wgpu::TextureView>,
    layout: wgpu::BindGroupLayout,
    /// What there is instead of cells that are twice as fine as the finest.
    empty: wgpu::TextureView,
    /// How bright black bodies are, for [`Pour::shine`].
    shine: [f32; SHINES],
    /// To pour smoke in, and to make the same at half the size.
    pour: [wgpu::ComputePipeline; 2],
    settings: wgpu::Buffer,
    /// What the processor brought last.
    much: wgpu::Buffer,
    /// How bright the cells of half the size are, as sums over those before: `fire` in `fire.wgsl`.
    fire: wgpu::Buffer,
    fire_layout: wgpu::BindGroupLayout,
    weigh: [wgpu::ComputePipeline; 2],
}

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

fn texture(gpu: &GpuContext, cells: [u32; 3], levels: u32) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("light-smoke"),
        size: wgpu::Extent3d {
            width: cells[0],
            height: cells[1],
            depth_or_array_layers: cells[2],
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    })
}

fn pipelines(
    gpu: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    source: &str,
    entries: [&str; 2],
) -> [wgpu::ComputePipeline; 2] {
    let module = gpu.shader("light-smoke", source);
    let layout = gpu
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("light-smoke"),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
    entries.map(|entry| {
        gpu.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
    })
}

/// What shaders find where there is no smoke.
pub(crate) fn nothing(gpu: &GpuContext) -> wgpu::TextureView {
    texture(gpu, [1; 3], 1).create_view(&Default::default())
}

impl Grid {
    /// Room for smoke with so many cells.
    pub fn new(gpu: &GpuContext, smoke: &Smoke) -> Result<Self, LightError> {
        smoke.check(gpu)?;
        let cells = smoke.cells;
        let device = &gpu.device;
        let half = cells.iter().max().is_some_and(|most| *most > 1);
        let texture = texture(gpu, cells, 1 + u32::from(half));
        let levels = (0..texture.mip_level_count())
            .map(|level| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let buffer = |ty| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("light-smoke"),
            entries: &[
                entry(0, buffer(wgpu::BufferBindingType::Uniform)),
                entry(
                    1,
                    buffer(wgpu::BufferBindingType::Storage { read_only: true }),
                ),
                entry(
                    2,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                ),
                entry(
                    3,
                    wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                ),
            ],
        });
        let fire_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("light-fire"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                ),
                entry(
                    1,
                    buffer(wgpu::BufferBindingType::Storage { read_only: false }),
                ),
            ],
        });
        let pour = pipelines(
            gpu,
            &layout,
            include_str!("shaders/smoke_pour.wgsl"),
            ["pour", "halve"],
        );
        let weigh = pipelines(
            gpu,
            &fire_layout,
            include_str!("shaders/fire_weigh.wgsl"),
            ["weigh", "add_up"],
        );
        let count: u32 = halves(cells).iter().product();
        let room = FIRE_HEAD + count.div_ceil(FIRE_GROUP) + count;
        let make = |label, size: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: usage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        Ok(Self {
            cells,
            view: texture.create_view(&Default::default()),
            levels,
            empty: nothing(gpu),
            shine: std::array::from_fn(|i| {
                let kelvins = 1000.0 / (SHINE_FIRST + SHINE_STEP * i as f64);
                libm::log(luminance(kelvins)) as f32
            }),
            pour,
            weigh,
            layout,
            fire_layout,
            fire: make("light-fire", 4 * room as usize, wgpu::BufferUsages::STORAGE),
            settings: make(
                "light-smoke-settings",
                size_of::<Pour>(),
                wgpu::BufferUsages::UNIFORM,
            ),
            much: make("light-smoke-cells", 16, wgpu::BufferUsages::STORAGE),
        })
    }

    pub fn cells(&self) -> [u32; 3] {
        self.cells
    }

    /// What shaders need of it.
    pub fn bound(&self) -> (&wgpu::TextureView, &wgpu::Buffer) {
        (&self.view, &self.fire)
    }

    /// Bring what the processor knows, if it knows it.
    pub fn bring(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        smoke: &Smoke,
    ) -> Result<(), LightError> {
        smoke.check(gpu)?;
        if smoke.much.is_empty() {
            return Ok(());
        }
        let bytes = 8 * smoke.much.len() as u64;
        gpu.make_room(encoder, &mut self.much, bytes)?;
        let heat = smoke.heat.iter().copied().chain(std::iter::repeat(0.0));
        let cells: Vec<[f32; 2]> = smoke
            .much
            .iter()
            .copied()
            .zip(heat)
            .map(Into::into)
            .collect();
        gpu.record_write(encoder, &self.much, &cells);
        let cells = Cells {
            heat: (!smoke.heat.is_empty()).then_some(1),
            kelvins: [0.0, 1.0],
            ..Cells::cold(2)
        };
        self.pour(gpu, encoder, &self.much, cells);
        Ok(())
    }

    /// Take the cells from a buffer.
    pub fn pour(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        from: &wgpu::Buffer,
        cells: Cells,
    ) {
        let settings = Pour {
            cells: self.cells,
            stride: cells.stride,
            heat: cells.heat.unwrap_or(u32::MAX),
            by_mass: cells.by_mass.into(),
            kelvins: cells.kelvins,
            shine: self.shine,
        };
        gpu.record_write(encoder, &self.settings, &[settings]);
        let view = wgpu::BindingResource::TextureView;
        let group = |layout, resources: &[wgpu::BindingResource<'_>]| {
            let entries: Vec<_> = (0..)
                .zip(resources)
                .map(|(binding, resource)| wgpu::BindGroupEntry {
                    binding,
                    resource: resource.clone(),
                })
                .collect();
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("light-smoke"),
                layout,
                entries: &entries,
            })
        };
        let poured = |read, write| {
            let settings = self.settings.as_entire_binding();
            let from = from.as_entire_binding();
            group(&self.layout, &[settings, from, view(read), view(write)])
        };
        let half = self.levels.last().unwrap_or(&self.view);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("light-smoke"),
            timestamp_writes: None,
        });
        let groups = |size: [u32; 3]| size.map(|n| n.div_ceil(4));
        let [x, y, z] = groups(self.cells);
        pass.set_pipeline(&self.pour[0]);
        pass.set_bind_group(0, &poured(&self.empty, &self.levels[0]), &[]);
        pass.dispatch_workgroups(x, y, z);
        if let [fine, half] = self.levels.as_slice() {
            let [x, y, z] = groups(halves(self.cells));
            pass.set_pipeline(&self.pour[1]);
            pass.set_bind_group(0, &poured(fine, half), &[]);
            pass.dispatch_workgroups(x, y, z);
        }
        let count: u32 = halves(self.cells).iter().product();
        let weighed = group(
            &self.fire_layout,
            &[view(half), self.fire.as_entire_binding()],
        );
        pass.set_bind_group(0, &weighed, &[]);
        for (made, groups) in self.weigh.iter().zip([count.div_ceil(FIRE_GROUP), 1]) {
            pass.set_pipeline(made);
            pass.dispatch_workgroups(groups, 1, 1);
        }
    }
}

/// How bright a black body is, in cd/m².
pub(crate) fn luminance(kelvins: f64) -> f64 {
    683.002 * integrate_blackbody_xyz(kelvins)[1]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Platinum that freezes, at 2,041.4 K, was the unit of light until 1979: 60 candelas for each square centimetre.
    #[test]
    fn platinum_is_as_bright_as_it_was() {
        let bright = luminance(2041.4);
        println!("{bright} cd/m²");
        assert!((bright / 6e5 - 1.0).abs() < 0.01, "{bright}");
    }

    /// The table is close to the exact colours between its rows, too: most of all for fires, and within about 1% for
    /// what is as hot as the Sun.
    #[test]
    fn colours_of_heat_are_close_together() {
        let rows = colours();
        for kelvins in (700..6000).step_by(37) {
            let want = Bands::of_heat(f64::from(kelvins));
            let most = if kelvins < 2000 { 0.002 } else { 0.012 };
            let at = (1000.0 / f64::from(kelvins) - SHINE_FIRST) / COLOUR_STEP;
            let part = at.fract() as f32;
            for band in 0..4 {
                let [a, b] = [0, 1].map(|i| rows[at as usize + i].0[band]);
                let off = a + (b - a) * part - want.0[band];
                assert!(
                    off.abs() < most,
                    "band {band} at {kelvins} K is off by {off}"
                );
            }
        }
    }
}
