//! Fourier's transform on the GPU.

use std::f64::consts::TAU;

use ferron_gpu::GpuContext;

use crate::lattice::{Stage, filled};

/// The longest line that fits into the memory all devices give a work group.
pub(crate) const LONGEST: u32 = 2048;

/// The transform of a buffer of `size[0]` times `size[1]` complex numbers, and the way back. They
/// have to be powers of two, up to [`LONGEST`]. There and back again multiplies by their number.
pub(crate) fn stages(gpu: &GpuContext, field: &wgpu::Buffer, size: [u32; 2]) -> [Vec<Stage>; 2] {
    [-1, 1].map(|sign| {
        let axis = |axis: usize| {
            let long = size[axis];
            if long == 1 {
                return None;
            }
            let turns: Vec<[f32; 2]> = (0..long / 2)
                .map(|n| {
                    let (sin, cos) = libm::sincos(TAU * f64::from(n) / f64::from(long));
                    rounded([cos, -sin])
                })
                .collect();
            let turns = filled(gpu, "turns", bytemuck::cast_slice(&turns));
            let [beside, next] = if axis == 0 { [1, size[0]] } else { [size[0], 1] };
            let source = format!(
                "const LONG: u32 = {long}u;\nconst BITS: u32 = {}u;\nconst BESIDE: u32 = {beside}u;\n\
                 const NEXT: u32 = {next}u;\nconst SIGN: f32 = {sign}.0;\n{}",
                long.ilog2(),
                include_str!("shaders/fft.wgsl")
            );
            let buffers = [(0, field), (1, &turns)];
            Some(Stage::new(gpu, &source, "transform", &buffers, [size[1 - axis], 1, 1]))
        };
        [axis(0), axis(1)].into_iter().flatten().collect()
    })
}

/// A turn as `f32`, rounded so that its size is as near to 1 as it gets. What is wrong with the
/// size would come back in every step, and waves would slowly grow or fade.
pub(crate) fn rounded(turn: [f64; 2]) -> [f32; 2] {
    let around = |value: f64| {
        let near = value as f32;
        [near, near.next_down(), near.next_up()]
    };
    let mut best = turn.map(|value| value as f32);
    let mut least = f64::INFINITY;
    for a in around(turn[0]) {
        for b in around(turn[1]) {
            let [x, y] = [a, b].map(f64::from);
            let off = (x * x + y * y - 1.0).abs();
            if off < least {
                (best, least) = ([a, b], off);
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use ferron_core::Rng;
    use ferron_gpu::read_buffer;

    use super::*;
    use crate::lattice::compute_pass;

    #[test]
    fn agrees_with_the_sum_and_gets_back() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        for size in [[2, 1], [32, 8], [256, 1], [4, 64]] {
            let count = (size[0] * size[1]) as usize;
            let mut rng = Rng::new(3, 0);
            let start: Vec<[f32; 2]> = (0..count)
                .map(|_| [0, 1].map(|_| rng.next_f32() - 0.5))
                .collect();
            let field = filled(&gpu, "field", bytemuck::cast_slice(&start));
            let [there, back] = stages(&gpu, &field, size);
            let run = |stages: &[Stage]| -> Vec<[f32; 2]> {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                let mut pass = compute_pass(&mut encoder, "transform");
                stages.iter().for_each(|stage| stage.encode(&mut pass));
                drop(pass);
                gpu.queue.submit(Some(encoder.finish()));
                read_buffer(&gpu, &field, count).expect("read the field")
            };
            let got = run(&there);
            let [wide, high] = size.map(|n| n as usize);
            let mut off: f64 = 0.0;
            for (i, got) in got.iter().enumerate() {
                let [kx, kz] = [i % wide, i / wide];
                let mut sum = [0.0, 0.0];
                for (j, value) in start.iter().enumerate() {
                    let turn = (kx * (j % wide)) as f64 / wide as f64
                        + (kz * (j / wide)) as f64 / high as f64;
                    let (sin, cos) = libm::sincos(-TAU * turn);
                    let [a, b] = value.map(f64::from);
                    sum[0] += a * cos - b * sin;
                    sum[1] += a * sin + b * cos;
                }
                off = off.max((sum[0] - f64::from(got[0])).abs());
                off = off.max((sum[1] - f64::from(got[1])).abs());
            }
            let again = run(&back);
            let lost = again.iter().zip(&start).map(|(a, b)| {
                (a[0] / count as f32 - b[0])
                    .abs()
                    .max((a[1] / count as f32 - b[1]).abs())
            });
            let lost = lost.fold(0.0, f32::max);
            println!("{size:?}: off by {off:.1e}, and by {lost:.1e} there and back");
            assert!(off < 1e-5 && lost < 5e-7);
        }
    }
}
