//! Flows that fade without changing their shape, which are exact solutions of the equations of
//! air that can't be squeezed: eddies in 2D (Taylor and Green 1937), and in 3D a flow whose
//! vorticity points along its velocity (Beltrami).

use std::f64::consts::TAU;

use ferron_fluids::air::{Air, Collision, Storage};
use ferron_fluids::{D2, D3, Dim};
use ferron_gpu::GpuContext;

use crate::common::{endless, gpu, run};

/// Velocity and pressure where the place counts from 0 to 2 pi, for a mean square speed of 1.
fn flow<D: Dim>(place: D::DVec) -> (D::DVec, f64) {
    let s = |axis: usize| libm::sin(place[axis]);
    let c = |axis: usize| libm::cos(place[axis]);
    if D::AXES == 2 {
        let speed = std::f64::consts::SQRT_2;
        let velocity = [speed * s(0) * c(1), -speed * c(0) * s(1)];
        let pressure = 0.5 * (libm::cos(2.0 * place[0]) + libm::cos(2.0 * place[1]));
        (D::dvec(|axis| velocity[axis]), pressure)
    } else {
        let size = 1.0 / 3.0_f64.sqrt();
        let velocity = D::dvec(|axis| [s(2) + c(1), s(0) + c(2), s(1) + c(0)][axis] * size);
        (velocity, 0.5 - 0.5 * D::dot(velocity, velocity))
    }
}

/// How wrong the velocity is after the eddies have lost half of their speed, as a part of what
/// is left. Finer grids have slower eddies, because the method is only exact if sound is much
/// faster than them.
fn error<D: Dim>(gpu: &GpuContext, cells: u32, collision: Collision, storage: Storage) -> f64 {
    let (viscosity, speed) = (0.02, 0.8 / f64::from(cells));
    let mut settings = endless::<D>(D::per_axis(|_| cells), viscosity);
    settings.collision = collision;
    settings.storage = storage;
    let k = TAU / f64::from(cells);
    let start = |at: D::Vec| {
        let (velocity, pressure) = flow::<D>(D::dvec(|axis| k * f64::from(at[axis])));
        (
            D::vec(|axis| (speed * velocity[axis]) as f32),
            (speed * speed * pressure) as f32,
        )
    };
    let mut air = Air::new(gpu, settings, 0, start).expect("the settings are fine");
    // The square of the wave number is 2 in 2D and 1 in 3D.
    let fading = f64::from(viscosity) * k * k * if D::AXES == 2 { 2.0 } else { 1.0 };
    let steps = libm::round(std::f64::consts::LN_2 / fading) as u32;
    run(gpu, &mut air, steps);
    let left = speed * libm::exp(-fading * f64::from(steps));
    let (mut wrong, mut all) = (0.0, 0.0);
    let found = air.read_flow(gpu).expect("the device works");
    for (cell, (velocity, _)) in found.iter().enumerate() {
        let mut rest = cell as u32;
        let place = D::dvec(|_| {
            let at = rest % cells;
            rest /= cells;
            k * (f64::from(at) + 0.5)
        });
        let right = flow::<D>(place).0 * left;
        let off = D::dvec(|axis| f64::from(velocity[axis])) - right;
        wrong += D::dot(off, off);
        all += D::dot(right, right);
    }
    (wrong / all).sqrt()
}

#[test]
fn eddies_in_2d_fade_as_they_should() {
    let gpu = gpu();
    let errors =
        [16, 32, 64].map(|cells| error::<D2>(&gpu, cells, Collision::Cumulants, Storage::Full));
    let order = libm::log2(errors[1] / errors[2]);
    println!(
        "2D: errors {:.2e} {:.2e} {:.2e}, order {order:.2}",
        errors[0], errors[1], errors[2]
    );
    assert!(errors[2] < 1e-4 && order > 1.7);
}

#[test]
fn eddies_in_3d_fade_as_they_should() {
    let gpu = gpu();
    let errors =
        [12, 24].map(|cells| error::<D3>(&gpu, cells, Collision::Cumulants, Storage::Full));
    let order = libm::log2(errors[0] / errors[1]);
    println!(
        "3D: errors {:.2e} {:.2e}, order {order:.2}",
        errors[0], errors[1]
    );
    assert!(errors[1] < 1e-2 && order > 1.9);
}
