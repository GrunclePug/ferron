//! The table of a kind of ice on the GPU.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::GpuContext;
use glam::Vec3;

use super::{INDEX, Ice};

/// Angles around the vertical and heights in the table, `ACROSS` and `DOWN` in `volume_ice_fill.wgsl`.
pub(super) const SIZE: [usize; 2] = [720, 720];
/// Bands of colours that crystals are followed for.
const BANDS: usize = 8;
/// Rows of the tables of the scene that it fills.
pub(in super::super::super) const ROWS: usize = SIZE[0] * SIZE[1];
/// Crystals that one group follows.
const GROUP: u32 = 64 * 16;
/// Groups for a pass, and for the first one after the Sun or the ice changed.
const GROUPS: [u32; 2] = [1024, 8192];
/// Groups after which more don't help.
const MOST_GROUPS: u32 = 1 << 20;

/// Uniform `Ice` in `shaders/volume_ice_fill.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IceRow {
    sun: [f32; 4],
    lengths: [f32; 4],
    kinds: [[f32; 4]; 3],
    index: [[f32; 4]; 3],
    first: u32,
    row: u32,
    pad: [u32; 2],
}

const _: () = assert!(size_of::<IceRow>() == 144);

/// Where a kind of ice sends the light of the Sun.
pub(in super::super::super) struct IceTable {
    ice: Ice,
    /// Towards the Sun, and the radius of its disc in degrees.
    sun: (Vec3, f32),
    /// Groups of crystals so far.
    groups: u32,
    settings: wgpu::Buffer,
    counts: wgpu::Buffer,
    sums: wgpu::Buffer,
    /// `fill`, `add_rows`, `add_bands` and `share_out`.
    kernels: [wgpu::ComputePipeline; 4],
}

impl IceTable {
    pub(in super::super::super) fn new(gpu: &GpuContext, ice: Ice, sun: (Vec3, f32)) -> Self {
        let source = include_str!("../../../shaders/volume_ice_fill.wgsl");
        let cells = (BANDS * ROWS) as u32;
        Self {
            ice,
            sun,
            groups: 0,
            settings: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("volume-ice"),
                size: size_of::<IceRow>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            counts: gpu.storage_buffer("volume-ice-counts", cells),
            sums: gpu.storage_buffer("volume-ice-sums", (BANDS * SIZE[1] + BANDS) as u32),
            kernels: ["fill", "add_rows", "add_bands", "share_out"]
                .map(|entry| gpu.compute_pipeline(source, entry)),
        }
    }

    /// Start over if the ice or the Sun is another one.
    pub(in super::super::super) fn set(&mut self, ice: Ice, sun: (Vec3, f32)) {
        if (ice, sun) != (self.ice, self.sun) {
            (self.ice, self.sun) = (ice, sun);
            self.groups = 0;
        }
    }

    /// Follow more crystals, and write the table for four wavelengths in nanometres to `tables`, from a row
    /// on.
    pub(in super::super::super) fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        lengths: [f64; 4],
        (tables, row): (&wgpu::Buffer, usize),
    ) {
        if self.groups == 0 {
            encoder.clear_buffer(&self.counts, 0, None);
        }
        let more = GROUPS[usize::from(self.groups == 0)].min(MOST_GROUPS - self.groups);
        let mut row = self.row(lengths, row as u32);
        row.first = self.groups * GROUP;
        self.groups += more;
        gpu.record_write(encoder, &self.settings, &[row]);
        let bound = [
            (0, &self.settings),
            (1, &self.counts),
            (2, &self.sums),
            (3, tables),
        ];
        let [across, down] = SIZE.map(|cells| cells.div_ceil(8) as u32);
        // Groups of each kernel, and which of the buffers it uses.
        let sizes = [
            ([more, 1], 0..2),
            ([(BANDS * SIZE[1]).div_ceil(64) as u32, 1], 1..3),
            ([1, 1], 2..3),
            ([across, down], 0..4),
        ];
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("volume-ice"),
            timestamp_writes: None,
        });
        for (kernel, ([x, y], used)) in self.kernels.iter().zip(sizes) {
            let group = gpu.bind_group(kernel, &bound[used]);
            pass.set_pipeline(kernel);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
    }

    fn row(&self, lengths: [f64; 4], row: u32) -> IceRow {
        let all: f32 = self.ice.kinds.iter().map(|kind| kind.share.max(0.0)).sum();
        let mut sum = 0.0;
        let kinds = self.ice.kinds.map(|kind| {
            sum += kind.share.max(0.0) / all.max(1e-9);
            // From corner to corner, a prism is 2 / cos 30° as wide as its sides are far from the middle.
            let half = kind.length.clamp(0.01, 100.0) * 1.154_700_5;
            [sum, kind.fall as u32 as f32, half, kind.swing.to_radians()]
        });
        let mut index = [[INDEX[9]; 4]; 3];
        for (at, value) in INDEX.iter().enumerate() {
            index[at / 4][at % 4] = *value;
        }
        let (toward, radius) = self.sun;
        IceRow {
            sun: toward.normalize().extend(radius.to_radians()).to_array(),
            lengths: lengths.map(|length| length as f32),
            kinds,
            index,
            first: 0,
            row,
            pad: [0; 2],
        }
    }
}
