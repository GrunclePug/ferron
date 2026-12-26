//! Haze with a shape, on a grid.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::GpuContext;
use glam::{Affine3A, Mat3A, Vec3, Vec4};

use crate::LightError;
use crate::layout::module;

/// Haze with a shape: smoke that rises, a cloud of dust, or steam. It is made of what [`World::haze`] says, and
/// a grid says how much of it is where. If there should be none anywhere else, see [`Haze::everywhere`].
///
/// [`World::haze`]: crate::World::haze
/// [`Haze::everywhere`]: crate::Haze::everywhere
#[derive(Clone, Debug, PartialEq)]
pub struct Smoke {
    /// Where its box is: this brings the cube from 0 to 1 there.
    pub place: Affine3A,
    /// How many cells it has along each side.
    pub cells: [u32; 3],
    /// How much haze is in each cell, as a multiple of where the haze is thickest: first along X, then Y, and
    /// then Z. If this is empty, a buffer on the graphics card has it: [`Stage::pour_smoke`].
    ///
    /// [`Stage::pour_smoke`]: crate::Stage::pour_smoke
    pub much: Vec<f32>,
    /// About as much as the thickest cells have. Light in smoke that is thicker is less sharp.
    pub most: f32,
}

impl Smoke {
    /// Smoke in a box that isn't turned, from its lowest corner, whose cells are cubes with sides of `size`
    /// metres.
    pub fn new(corner: Vec3, size: f32, cells: [u32; 3], much: Vec<f32>) -> Self {
        let sides = size * Vec3::from(cells.map(|n| n as f32));
        Self {
            place: Affine3A::from_scale_rotation_translation(sides, glam::Quat::IDENTITY, corner),
            cells,
            most: much.iter().fold(0.0, |most: f32, v| most.max(*v)),
            much,
        }
    }

    /// How many cells there are.
    pub fn count(&self) -> usize {
        self.cells.iter().map(|n| *n as usize).product()
    }

    /// A ball around the box.
    pub(crate) fn ball(&self) -> (Vec3, f32) {
        let half = Mat3A::from(self.place.matrix3) * 0.5;
        let middle = self.place.transform_point3(Vec3::splat(0.5));
        let corner = |x: f32, y: f32| (half * glam::Vec3A::new(x, y, 1.0)).length();
        let radius = corner(1.0, 1.0)
            .max(corner(-1.0, 1.0))
            .max(corner(1.0, -1.0))
            .max(corner(-1.0, -1.0));
        (middle, radius)
    }

    pub(crate) fn row(&self) -> SmokeRow {
        let cells = Vec3::from(self.cells.map(|n| n as f32));
        let into = Affine3A::from_scale(cells) * self.place.inverse();
        let [x, y, z] = [
            into.matrix3.row(0),
            into.matrix3.row(1),
            into.matrix3.row(2),
        ];
        SmokeRow {
            x: Vec3::from(x).extend(into.translation.x),
            y: Vec3::from(y).extend(into.translation.y),
            z: Vec3::from(z).extend(into.translation.z),
            cells,
            most: if self.most.is_finite() {
                self.most.max(1e-6)
            } else {
                1.0
            },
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
    /// From the world to cells, as rows.
    pub x: Vec4,
    pub y: Vec4,
    pub z: Vec4,
    pub cells: Vec3,
    /// 0 if there is none.
    pub most: f32,
}

/// `Pour` in `smoke_pour.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Pour {
    cells: [u32; 3],
    /// How many numbers a cell has in the buffer.
    stride: u32,
}

/// The grid on the graphics card, at full size and at half of it.
pub(crate) struct Grid {
    cells: [u32; 3],
    view: wgpu::TextureView,
    levels: Vec<wgpu::TextureView>,
    layout: wgpu::BindGroupLayout,
    pour: wgpu::ComputePipeline,
    halve: wgpu::ComputePipeline,
    settings: wgpu::Buffer,
    /// What the processor brought last.
    much: wgpu::Buffer,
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
        let module = module(
            gpu,
            "light-smoke",
            include_str!("shaders/smoke_pour.wgsl").to_owned(),
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("light-smoke"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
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
            pour: pipeline("pour"),
            halve: pipeline("halve"),
            layout,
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

    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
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
        let bytes = size_of_val(smoke.much.as_slice()) as u64;
        gpu.make_room(encoder, &mut self.much, bytes)?;
        gpu.record_write(encoder, &self.much, &smoke.much);
        self.pour(gpu, encoder, &self.much, 1);
        Ok(())
    }

    /// Take the cells from a buffer in which each has `stride` numbers, and the first says how much there is.
    pub fn pour(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        from: &wgpu::Buffer,
        stride: u32,
    ) {
        let settings = Pour {
            cells: self.cells,
            stride,
        };
        gpu.record_write(encoder, &self.settings, &[settings]);
        let group = |read: &wgpu::TextureView, write: &wgpu::TextureView| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("light-smoke"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.settings.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: from.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(read),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(write),
                    },
                ],
            })
        };
        let empty = nothing(gpu);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("light-smoke"),
            timestamp_writes: None,
        });
        let groups = |size: [u32; 3]| size.map(|n| n.div_ceil(4));
        let [x, y, z] = groups(self.cells);
        pass.set_pipeline(&self.pour);
        pass.set_bind_group(0, &group(&empty, &self.levels[0]), &[]);
        pass.dispatch_workgroups(x, y, z);
        if let [fine, half] = self.levels.as_slice() {
            let [x, y, z] = groups(self.cells.map(|n| (n / 2).max(1)));
            pass.set_pipeline(&self.halve);
            pass.set_bind_group(0, &group(fine, half), &[]);
            pass.dispatch_workgroups(x, y, z);
        }
    }
}
