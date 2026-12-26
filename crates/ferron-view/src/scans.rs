//! What a scanner found, in space: skin like glass around hard things, cut open to show a slice, and
//! the panel with the picture that is on it right now.

use bytemuck::{Pod, Zeroable};
use ferron_core::glam::{Mat4, Vec3};
use ferron_gpu::{GpuContext, wgpu};

use crate::camera::{Camera, Picture};
use crate::fields::{cover, covering, written};

/// The numbers of a scan. Its middle is at 0.
#[derive(Clone, Copy, Debug)]
pub struct ScanBuffers<'a> {
    /// One `f32` for each cell. x goes fastest, and z slowest.
    pub values: &'a wgpu::Buffer,
    pub cells: [u32; 3],
    /// How wide a cell is.
    pub cell: f32,
}

/// A flat picture that stands in space next to the scan.
#[derive(Clone, Copy, Debug)]
pub struct Panel<'a> {
    /// The share of the light that arrives in each pixel, row by row, from its upper left corner.
    pub values: &'a wgpu::Buffer,
    /// How many `f32` come before them.
    pub first: u32,
    pub size: [u32; 2],
    /// Its middle, from one side to the other, and from its top to its bottom.
    pub center: Vec3,
    pub right: Vec3,
    pub down: Vec3,
}

/// Where a scan is cut open.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cut {
    /// Which axis it goes across, and where.
    pub axis: usize,
    pub at: f32,
    /// Whether what is above that is gone, and not what is below.
    pub above: bool,
}

/// How a scan looks.
#[derive(Clone, Copy, Debug)]
pub struct ScanStyle {
    /// Where the outside of a thing is, and where something hard begins in it.
    pub levels: [f32; 2],
    /// Linear sRGB of both.
    pub colours: [[f32; 3]; 2],
    /// How much the outside hides, from 0 to 1.
    pub cover: f32,
    pub cut: Option<Cut>,
    /// The numbers that are black and white on the cut and on the panel, there as -ln of the light.
    pub windows: [[f32; 2]; 2],
}

/// `Load` in `scan_load.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Load {
    size: [u32; 3],
    _pad: u32,
}

/// `Scan` in `scan.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    back: [[f32; 4]; 4],
    eye: [f32; 3],
    cell: f32,
    half: [f32; 3],
    cover: f32,
    skin: [f32; 3],
    skin_level: f32,
    hard: [f32; 3],
    hard_level: f32,
    light: [f32; 3],
    cut_axis: u32,
    up: [f32; 3],
    cut_at: f32,
    center: [f32; 3],
    first: u32,
    right: [f32; 3],
    columns: u32,
    down: [f32; 3],
    rows: u32,
    windows: [[f32; 2]; 2],
    picture: [f32; 2],
    cut_side: f32,
    _pad: f32,
}

const _: () = assert!(size_of::<Uniform>() == 240);

/// Draws scans.
pub struct ScanRenderer {
    copy: wgpu::ComputePipeline,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    load: wgpu::Buffer,
    uniform: wgpu::Buffer,
    /// The slope and the value in each cell, made again if the size changes.
    texture: Option<wgpu::Texture>,
}

impl ScanRenderer {
    /// Prepare to draw to textures of `format`, as light that isn't toned yet.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let uniform = wgpu::BufferUsages::UNIFORM;
        Self {
            copy: gpu.compute_pipeline(include_str!("shaders/scan_load.wgsl"), "copy"),
            pipeline: covering(gpu, "scan", include_str!("shaders/scan.wgsl"), format),
            sampler: gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("scan"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            load: written(gpu, "scan-load", size_of::<Load>(), uniform),
            uniform: written(gpu, "scan", size_of::<Uniform>(), uniform),
            texture: None,
        }
    }

    /// Record a picture of a scan. `place` goes from the scan to the world of the camera, which has
    /// to be one in space.
    #[expect(
        clippy::too_many_arguments,
        reason = "a renderer needs a device, a target, a camera and what to draw"
    )]
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        (camera, place): (&Camera, Mat4),
        style: &ScanStyle,
        scan: ScanBuffers<'_>,
        panel: Panel<'_>,
    ) {
        let size = scan.cells;
        let extent = wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: size[2],
        };
        self.texture.take_if(|texture| texture.size() != extent);
        let view = self
            .texture
            .get_or_insert_with(|| {
                gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("scan"),
                    size: extent,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        gpu.record_write(encoder, &self.load, &[Load { size, _pad: 0 }]);
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scan-load"),
            layout: &self.copy.get_bind_group_layout(0),
            entries: &[
                entry(0, self.load.as_entire_binding()),
                entry(1, scan.values.as_entire_binding()),
                entry(2, wgpu::BindingResource::TextureView(&view)),
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("scan-load"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.copy);
        pass.set_bind_group(0, &group, &[]);
        let [x, y, z] = size.map(|cells| cells.div_ceil(4));
        pass.dispatch_workgroups(x, y, z);
        drop(pass);

        let to_view = camera.view() * place;
        let projection = camera.projection(target.width as f32 / target.height as f32);
        let to_scan = place.inverse();
        // The light comes from above and a little from the side of the eye.
        let side = to_view
            .inverse()
            .transform_vector3(Vec3::new(-0.55, 0.0, 0.55));
        let up = to_scan.transform_vector3(Vec3::Y).normalize();
        let uniform = Uniform {
            back: (projection * to_view).inverse().to_cols_array_2d(),
            eye: to_view.inverse().transform_point3(Vec3::ZERO).to_array(),
            cell: scan.cell,
            half: size.map(|cells| 0.5 * cells as f32 * scan.cell),
            cover: style.cover,
            skin: style.colours[0],
            skin_level: style.levels[0],
            hard: style.colours[1],
            hard_level: style.levels[1],
            light: (side.normalize() * 0.7 + up).normalize().to_array(),
            cut_axis: style.cut.map_or(3, |cut| cut.axis as u32),
            up: up.to_array(),
            cut_at: style.cut.map_or(0.0, |cut| cut.at),
            center: panel.center.to_array(),
            first: panel.first,
            right: panel.right.to_array(),
            columns: panel.size[0],
            down: panel.down.to_array(),
            rows: panel.size[1],
            windows: style.windows,
            picture: [target.width as f32, target.height as f32],
            cut_side: style
                .cut
                .map_or(1.0, |cut| if cut.above { 1.0 } else { -1.0 }),
            _pad: 0.0,
        };
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scan"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, self.uniform.as_entire_binding()),
                entry(1, wgpu::BindingResource::TextureView(&view)),
                entry(2, wgpu::BindingResource::Sampler(&self.sampler)),
                entry(3, panel.values.as_entire_binding()),
            ],
        });
        cover(encoder, "scan", target.view, &self.pipeline, &group);
    }
}

#[cfg(test)]
mod tests {
    use ferron_gpu::read_rgba8_texture;
    use wgpu::util::DeviceExt as _;

    use super::*;

    const CELLS: usize = 32;
    const SIZE: u32 = 65;

    /// A ball of 40 with a radius of 6 in one of 20 with a radius of 12, seen along y.
    fn picture(style: &ScanStyle) -> Vec<[u8; 4]> {
        let gpu = GpuContext::new_headless(true).unwrap();
        let values: Vec<f32> = (0..CELLS * CELLS * CELLS)
            .map(|i| {
                let at = [i % CELLS, i / CELLS % CELLS, i / CELLS / CELLS];
                let far = Vec3::from(at.map(|v| v as f32 - 15.5)).length();
                match far {
                    far if far < 6.0 => 40.0,
                    far if far < 12.0 => 20.0,
                    _ => 0.0,
                }
            })
            .collect();
        let buffer = |values: &[f32]| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(values),
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };
        let (values, light) = (buffer(&values), buffer(&[1.0]));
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
        let camera = Camera::Orbit {
            target: Vec3::ZERO,
            distance: 100.0,
            azimuth: 0.0,
            elevation: 0.0,
            fov: 0.35,
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        ScanRenderer::new(&gpu, target.format()).encode(
            &gpu,
            &mut encoder,
            Picture {
                view: &target.create_view(&Default::default()),
                width: SIZE,
                height: SIZE,
            },
            (&camera, Mat4::IDENTITY),
            style,
            ScanBuffers {
                values: &values,
                cells: [CELLS as u32; 3],
                cell: 1.0,
            },
            Panel {
                values: &light,
                first: 0,
                size: [1, 1],
                center: Vec3::splat(1e4),
                right: Vec3::X,
                down: Vec3::Y,
            },
        );
        gpu.queue.submit(Some(encoder.finish()));
        read_rgba8_texture(&gpu, &target, SIZE, SIZE)
            .unwrap()
            .as_chunks::<4>()
            .0
            .to_vec()
    }

    #[test]
    fn hard_things_show_through_the_outside() {
        let style = ScanStyle {
            levels: [10.0, 30.0],
            colours: [[0.9, 0.1, 0.1], [0.1, 0.9, 0.1]],
            cover: 0.2,
            cut: None,
            windows: [[0.0, 40.0], [0.0, 1.0]],
        };
        let seen = picture(&style);
        // The picture is 35 cells high at the distance of the middle.
        let at = |x: f32, y: f32| {
            let [x, y] = [x, -y].map(|v| (32.0 + v * SIZE as f32 / 35.3) as usize);
            seen[y * SIZE as usize + x]
        };
        let [hard, skin, nothing] = [at(1.0, 2.0), at(0.0, 9.0), at(15.0, 15.0)];
        assert!(hard[1] > hard[0] && hard[1] > 60, "{hard:?}");
        assert!(skin[0] > skin[1] && skin[0] > 30, "{skin:?}");
        assert!(nothing[0] < 40 && nothing[1] < 40, "{nothing:?}");
    }

    #[test]
    fn a_cut_shows_the_numbers() {
        let style = |axis, above| ScanStyle {
            levels: [10.0, 30.0],
            colours: [[0.9, 0.1, 0.1], [0.1, 0.9, 0.1]],
            cover: 0.2,
            // Everything in front of the middle is gone.
            cut: Some(Cut {
                axis,
                at: 0.0,
                above,
            }),
            windows: [[0.0, 40.0], [0.0, 1.0]],
        };
        let shown = [(0, true), (0, false), (2, true), (2, false)].map(|(axis, above)| {
            let seen = picture(&style(axis, above));
            let at = |x: usize| seen[32 * SIZE as usize + 32 + x];
            [at(0), at(16)]
        });
        // One of the four faces the eye, wherever it is.
        let grey = |[r, g, b]: [u8; 3]| r.abs_diff(g) < 12 && g.abs_diff(b) < 25;
        let cut = shown.iter().filter(|[middle, side]| {
            let [middle, side] = [middle, side].map(|p| [p[0], p[1], p[2]]);
            grey(middle) && grey(side) && middle[1] > 200 && (90..200).contains(&side[1])
        });
        assert_eq!(cut.count(), 1, "{shown:?}");
    }
}
