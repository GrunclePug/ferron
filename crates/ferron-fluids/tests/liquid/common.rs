//! Running a liquid and looking at it from the CPU.

use ferron_fluids::Dim;
use ferron_fluids::liquid::{Fill, Liquid, LiquidSettings, PARKED, Solid, Substance};
use ferron_gpu::{GpuContext, read_buffer};

/// Lavapipe, or the graphics card with `FERRON_HARDWARE=1`, which is for the larger tables.
pub fn device() -> GpuContext {
    let hardware = std::env::var_os("FERRON_HARDWARE").is_some();
    GpuContext::new_headless(!hardware).expect("there is such a device")
}

/// Water without surface tension, for tests in which it doesn't matter.
pub const PLAIN: Substance = Substance {
    density: 1000.0,
    viscosity: 0.001,
    tension: 0.0,
};

/// One particle.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Particle {
    pub position: [f64; 3],
    pub velocity: [f64; 3],
    pub kind: u32,
    pub pressure: f64,
}

/// A liquid with the device it is on.
pub struct Run<D: Dim> {
    pub gpu: GpuContext,
    pub liquid: Liquid<D>,
}

impl<D: Dim> Run<D> {
    pub fn new(settings: LiquidSettings<D>, fill: &Fill<D>, solids: &[Solid<D>]) -> Self {
        let gpu = device();
        let liquid = Liquid::new(&gpu, settings, fill, solids).expect("valid settings");
        Self { gpu, liquid }
    }

    /// Run steps in one submission.
    pub fn step(&mut self, steps: u32) {
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        self.liquid.encode(&self.gpu, &mut encoder, steps);
        self.gpu.queue.submit(Some(encoder.finish()));
    }

    /// Run for this many seconds, or half a step more or less.
    pub fn pass(&mut self, seconds: f64) {
        let step = f64::from(self.liquid.settings().time_step);
        let mut left = libm::round(seconds / step) as u32;
        while left > 0 {
            let now = left.min(20);
            self.step(now);
            left -= now;
        }
    }

    /// All particles, by their number in the fill.
    pub fn state(&self) -> Vec<Particle> {
        let count = self.liquid.count() as usize;
        let read = |buffer, width| -> Vec<f32> {
            read_buffer(&self.gpu, buffer, count * width).expect("the buffer can be read")
        };
        let positions = read(self.liquid.positions(), D::AXES);
        let velocities = read(self.liquid.velocities(), D::AXES);
        let pressures = read(self.liquid.pressures(), 2);
        let labels: Vec<u32> =
            read_buffer(&self.gpu, self.liquid.labels(), count).expect("the labels can be read");
        let mut state = vec![None; count];
        for (i, label) in labels.iter().enumerate() {
            let vector = |list: &[f32]| {
                std::array::from_fn(|axis| {
                    if axis < D::AXES {
                        f64::from(list[i * D::AXES + axis])
                    } else {
                        0.0
                    }
                })
            };
            let particle = Particle {
                position: vector(&positions),
                velocity: vector(&velocities),
                kind: label & 0xff,
                pressure: f64::from(pressures[i * 2]),
            };
            let before = state[(label >> 8) as usize].replace(particle);
            assert_eq!(before, None, "number {} is there twice", label >> 8);
        }
        state
            .into_iter()
            .map(|particle| particle.expect("every particle is still there"))
            .collect()
    }

    /// The particles that aren't parked.
    pub fn wet(&self) -> Vec<Particle> {
        let mut state = self.state();
        state.retain(|particle| particle.kind != PARKED);
        state
    }
}

pub fn mean(values: impl IntoIterator<Item = f64>) -> f64 {
    let (sum, count) = values
        .into_iter()
        .fold((0.0, 0.0), |(sum, count), value| (sum + value, count + 1.0));
    sum / count
}

/// The mean kinetic energy of the particles for each kilogram.
pub fn energy(state: &[Particle]) -> f64 {
    mean(
        state
            .iter()
            .map(|p| 0.5 * p.velocity.iter().map(|v| v * v).sum::<f64>()),
    )
}
