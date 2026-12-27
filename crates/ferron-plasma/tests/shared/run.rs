//! What all tests of gas need.

use ferron_gpu::GpuContext;
use ferron_plasma::{Plasma, Settings, Start, State};

pub fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// Take steps, not too many at once.
pub fn steps(gpu: &GpuContext, plasma: &mut Plasma, mut steps: u32) {
    while steps > 0 {
        let some = steps.min(40);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        plasma.encode(gpu, &mut encoder, some);
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle().expect("the device works");
        steps -= some;
    }
}

/// Go on until a time.
pub fn until(gpu: &GpuContext, plasma: &mut Plasma, time: f64) {
    plasma.stop_at(time);
    for _ in 0..10_000 {
        steps(gpu, plasma, 40);
        if plasma.read_progress(gpu).expect("the device works").time >= time * (1.0 - 1e-6) {
            return;
        }
    }
    panic!("the run is stuck");
}

pub fn start(gpu: &GpuContext, settings: Settings, start: &Start<'_>) -> Plasma {
    Plasma::new(gpu, settings, start).expect("the settings are fine")
}

/// The gas in all cells, as `f64`.
pub fn gas(gpu: &GpuContext, plasma: &Plasma) -> Vec<State> {
    let wide = |q: &State<f32>| State {
        density: q.density.into(),
        pressure: q.pressure.into(),
        speed: q.speed.map(f64::from),
        field: q.field.map(f64::from),
    };
    let gas = plasma.read_gas(gpu).expect("the device works");
    gas.iter().map(wide).collect()
}

/// Density, pressure, speed and field in a row.
pub fn numbers(q: &State) -> [f64; 8] {
    let ([x, y, z], [a, b, c]) = (q.speed, q.field);
    [q.density, q.pressure, x, y, z, a, b, c]
}
