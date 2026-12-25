//! When light arrives: the clock that paths of light carry with them.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::GpuContext;

use super::scene::MOST_THINGS;

/// Speed of light in a vacuum, in metres per second.
pub const LIGHT_SPEED: f64 = 299_792_458.0;

/// Whose clock tells when light arrives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Watch {
    /// One at each place that the eye sees. The picture shows where light is at that moment, as if
    /// nothing were lost on the way to the eye. Light seen through glass or in a mirror counts where
    /// it leaves the last place that isn't smooth.
    #[default]
    There,
    /// The one of the eye, as for a real camera with a very fast shutter. What is far away shows
    /// later, so light that comes towards the eye seems to be faster than light.
    Eye,
}

/// Cuts time into slices. All lamps flash once at zero, for no time at all. Light from the Sun and the
/// sky comes in flat waves, which are one and a half times the size of the scene away from its middle
/// then.
///
/// In glass, light is slower by [`super::spectrum::Glass::group_index`]. Air counts as a vacuum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Clock {
    /// Whose time it is.
    pub watch: Watch,
    /// When the first slice begins, in seconds.
    pub start: f64,
    /// How long each slice is, in seconds.
    pub step: f64,
    /// Brightness that is about white in the still picture. Slices count light in whole numbers of
    /// 1/65536 of this, and are full at 65536 times this, summed over all passes.
    pub white: f32,
}

impl Default for Clock {
    /// Slices of 100 picoseconds, which are 3 cm of the way of light.
    fn default() -> Self {
        Self {
            watch: Watch::There,
            start: 0.0,
            step: 1e-10,
            white: 1.0,
        }
    }
}

/// How long the lamps shine, seen from one moment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moment {
    /// The time, in seconds.
    pub now: f64,
    /// How long the lamps shine.
    pub pulse: Pulse,
    /// Part of the still picture that is added, so that the scene can be seen where there is no light
    /// at this moment.
    pub still: f32,
}

/// How long the lamps shine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Pulse {
    /// A flash around zero. Its strength follows a bell curve, which is half as high this many seconds
    /// apart.
    Flash(f64),
    /// From zero on. After long enough, this is the still picture.
    On,
}

impl Default for Moment {
    fn default() -> Self {
        Self {
            now: 0.0,
            pulse: Pulse::Flash(3e-10),
            still: 0.0,
        }
    }
}

/// What the shaders of a [`super::Tracer`] know about time. They take longer with more of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Timing {
    /// Nothing.
    None,
    /// How much light arrives at one [`Moment`].
    Moment,
    /// All light, in this many slices for each pixel.
    Slices(u32),
}

/// `struct Clock` in `shaders/volume_clock.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct ClockRow {
    start: f32,
    step: f32,
    slices: u32,
    whole: u32,
    /// Where light from the Sun and the sky starts, which the scene says.
    pub(super) far: f32,
    unit: f32,
    now: f32,
    pulse: f32,
    still: f32,
    pad: [f32; 3],
    /// The group index of each thing.
    pub(super) groups: [[f32; 4]; MOST_THINGS],
}

const _: () = assert!(size_of::<ClockRow>() == 48 + 16 * MOST_THINGS);

/// Steps of light in a slice for one unit of white.
const FINE: f32 = 65_536.0;

/// A time in seconds, as the way that light goes in it.
pub(super) fn way(seconds: f64) -> f32 {
    (seconds * LIGHT_SPEED) as f32
}

/// What a [`super::Tracer`] with a clock has on the graphics card.
pub(super) struct Timed {
    pub(super) timing: Timing,
    pub(super) clock: Clock,
    pub(super) moment: Moment,
    pub(super) row: wgpu::Buffer,
    /// How far light has come at each mark.
    pub(super) ways: wgpu::Buffer,
    /// X, Y and Z of each slice of each pixel.
    pub(super) slices: Option<[wgpu::Buffer; 3]>,
}

impl Timed {
    /// None if nobody wants to know the time.
    pub(super) fn new(gpu: &GpuContext, timing: Timing, pixels: u32, marks: u32) -> Option<Self> {
        (timing != Timing::None).then(|| Self {
            timing,
            clock: Clock::default(),
            moment: Moment::default(),
            row: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("volume-clock"),
                size: size_of::<ClockRow>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            ways: Self::ways(gpu, marks),
            slices: Self::slices(gpu, timing, pixels),
        })
    }

    pub(super) fn ways(gpu: &GpuContext, marks: u32) -> wgpu::Buffer {
        gpu.storage_buffer("volume-mark-ways", 4 * marks)
    }

    pub(super) fn slices(
        gpu: &GpuContext,
        timing: Timing,
        pixels: u32,
    ) -> Option<[wgpu::Buffer; 3]> {
        let Timing::Slices(slices) = timing else {
            return None;
        };
        let labels = ["volume-slices-x", "volume-slices-y", "volume-slices-z"];
        Some(labels.map(|label| gpu.storage_buffer(label, pixels * slices)))
    }

    /// Without what belongs to the scene.
    pub(super) fn row(&self) -> ClockRow {
        let (pulse, now) = match self.moment.pulse {
            Pulse::Flash(length) => (way(length), way(self.moment.now)),
            // The shader takes this for a lamp that goes on.
            Pulse::On => (0.0, way(self.moment.now)),
        };
        ClockRow {
            start: way(self.clock.start),
            step: way(self.clock.step),
            slices: match self.timing {
                Timing::Slices(slices) => slices,
                Timing::None | Timing::Moment => 0,
            },
            whole: u32::from(self.clock.watch == Watch::Eye),
            unit: self.unit(),
            now,
            pulse,
            still: self.moment.still,
            ..ClockRow::zeroed()
        }
    }

    /// Whole numbers in a slice for one unit of light.
    pub(super) fn unit(&self) -> f32 {
        FINE / self.clock.white.max(1e-12)
    }
}

/// Limits that a device needs for this, on top of those of the film.
pub(super) fn required_limits(timing: Timing, pixels: u64, marks: u64) -> wgpu::Limits {
    let defaults = wgpu::Limits::default();
    let (slices, buffers) = match timing {
        Timing::None => return defaults,
        Timing::Moment => (0, 9),
        Timing::Slices(slices) => (u64::from(slices), 12),
    };
    let largest = (16 * marks).max(4 * pixels * slices);
    wgpu::Limits {
        max_storage_buffer_binding_size: defaults.max_storage_buffer_binding_size.max(largest),
        max_buffer_size: defaults.max_buffer_size.max(largest),
        max_storage_buffers_per_shader_stage: defaults
            .max_storage_buffers_per_shader_stage
            .max(buffers),
        ..defaults
    }
}
