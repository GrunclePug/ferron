//! Fourier's transform as a part of other shaders: whole lines of a grid in the memory of a work
//! group, so that a shader can change the waves in between without writing them down.

use std::f64::consts::TAU;

/// WGSL for the transform of some lines at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lines {
    /// How many numbers there are in a line: a power of two up to [`Lines::LONGEST`].
    pub long: u32,
    /// How many lines a work group has.
    pub lines: u32,
}

impl Lines {
    /// The longest line that fits into the memory that all devices give a work group.
    pub const LONGEST: u32 = 2048;

    /// As many lines as fit, up to 16. `count` is how many there are next to each other, and has to
    /// be a power of two.
    ///
    /// # Panics
    ///
    /// If one of the numbers isn't a power of two, or a line is longer than [`Lines::LONGEST`].
    pub fn new(long: u32, count: u32) -> Self {
        assert!(long.is_power_of_two() && long <= Self::LONGEST && count.is_power_of_two());
        let lines = (Self::LONGEST / long).min(count).min(16);
        Self { long, lines }
    }

    /// WGSL to put in front of a shader. `binding` in group 0 is for [`Lines::turns`]. It has:
    ///
    /// * `LONG` and `LINES`, and `lines: array<vec2<f32>, LONG * LINES>` in the memory of the work
    ///   group.
    /// * `CREW`: how many threads the work group has to have.
    /// * `there(k)` and `back(k)`: the transform and the way back, to call from all threads with
    ///   their number. Both together multiply by `LONG`. Before each there has to be a barrier, so
    ///   that all threads are done with `lines`.
    /// * `wave_in(place) -> i32`: which wave is in a place of a line after `there`.
    /// * `times(a, b)`: the product of two complex numbers.
    pub fn wgsl(&self, binding: u32) -> String {
        let Self { long, lines } = self;
        format!(
            "const LONG: u32 = {long}u;\nconst LINES: u32 = {lines}u;\nconst BITS: u32 = {}u;\n\
             @group(0) @binding({binding}) var<storage, read> turns: array<vec4<f32>>;\n{}",
            long.ilog2(),
            include_str!("shaders/lines.wgsl")
        )
    }

    /// What the binding `turns` has to hold: all turns by a part of a line, clockwise, for the way
    /// there and then for the way back.
    ///
    /// With `f32`, the size of a turn can't be exactly 1. The same parts of a wave would grow or
    /// fade a little each time, and that adds up over many steps. So those for the way back are
    /// rounded such that they undo what those for the way there do to the size.
    pub fn turns(&self) -> Vec<[f32; 4]> {
        (0..self.long)
            .map(|n| {
                let angle = -TAU * f64::from(n) / f64::from(self.long);
                let (sin, cos) = libm::sincos(angle);
                let there = [cos, sin].map(|x| x as f32);
                let back = rounded(angle, power(there));
                [there[0], there[1], back[0], back[1]]
            })
            .collect()
    }

    /// What to multiply the waves with after `there`, in the order in which they are then: a turn
    /// by an angle for each wave, which gets its number from [`Lines::wave_in`]. It also takes
    /// away the factor of `there` and `back`.
    pub fn phases(&self, angle: impl Fn(i32) -> f64) -> Vec<[f32; 2]> {
        let by = 1.0 / self.long as f32;
        (0..self.long)
            .map(|place| rounded(angle(self.wave_in(place)), 1.0).map(|part| part * by))
            .collect()
    }

    /// The number with its bits the other way around.
    fn reversed(&self, place: u32) -> u32 {
        if self.long == 1 {
            0
        } else {
            place.reverse_bits() >> (32 - self.long.ilog2())
        }
    }

    /// Which wave is in a place of a line after `there`, like `wave_in` in the shader.
    pub fn wave_in(&self, place: u32) -> i32 {
        let turns = self.reversed(place).cast_signed();
        let long = self.long.cast_signed();
        if 2 * turns >= long {
            turns - long
        } else {
            turns
        }
    }
}

/// A turn by an angle as a complex number, rounded such that its power times `with` is as near to 1 as it
/// gets.
fn rounded(angle: f64, with: f64) -> [f32; 2] {
    let (sin, cos) = libm::sincos(angle);
    let mut best = [cos as f32, sin as f32];
    let mut least = f64::INFINITY;
    for x in nearest(cos) {
        for y in nearest(sin) {
            let off = (power([x, y]) * with - 1.0).abs();
            if off < least {
                (best, least) = ([x, y], off);
            }
        }
    }
    best
}

fn power([x, y]: [f32; 2]) -> f64 {
    f64::from(x) * f64::from(x) + f64::from(y) * f64::from(y)
}

/// The five `f32` around a number, the nearest one first.
fn nearest(value: f64) -> [f32; 5] {
    let near = value as f32;
    let [below, above] = [near.next_down(), near.next_up()];
    [near, below, above, below.next_down(), above.next_up()]
}

#[cfg(test)]
mod tests {
    use ferron_core::Rng;

    use super::*;
    use crate::{GpuContext, read_buffer};

    /// Transforms a buffer of lines, and writes the waves down before it goes back.
    const SHADER: &str = "
        @group(0) @binding(1) var<storage, read_write> field: array<vec2<f32>>;
        @group(0) @binding(2) var<storage, read_write> waves: array<vec2<f32>>;
        @compute @workgroup_size(CREW)
        fn both(
            @builtin(workgroup_id) group: vec3<u32>,
            @builtin(local_invocation_index) k: u32,
        ) {
            let first = group.x * LONG * LINES;
            for (var i = k; i < LONG * LINES; i += CREW) {
                lines[i] = field[first + i];
            }
            workgroupBarrier();
            there(k);
            for (var i = k; i < LONG * LINES; i += CREW) {
                let wave = u32(wave_in(i % LONG) + i32(LONG)) % LONG;
                waves[first + i / LONG * LONG + wave] = lines[i];
            }
            // Not before all threads have read them.
            workgroupBarrier();
            back(k);
            for (var i = k; i < LONG * LINES; i += CREW) {
                field[first + i] = lines[i];
            }
        }";

    #[test]
    fn agrees_with_the_sum_and_gets_back() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let mut rng = Rng::new(3, 0);
        for (long, count) in [(2, 4), (4, 1), (8, 64), (32, 8), (128, 4), (2048, 2)] {
            let lines = Lines::new(long, count);
            let source = lines.wgsl(0) + SHADER;
            let pipeline = gpu.compute_pipeline(&source, "both");
            let numbers = long * count;
            let [turns, field, waves] =
                [2 * long, numbers, numbers].map(|count| gpu.storage_buffer("numbers", count * 2));
            let start: Vec<[f32; 2]> = (0..numbers)
                .map(|_| [0, 1].map(|_| rng.next_f32() - 0.5))
                .collect();
            let group = gpu.bind_group(&pipeline, &[(0, &turns), (1, &field), (2, &waves)]);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            gpu.record_write(&mut encoder, &turns, &lines.turns());
            gpu.record_write(&mut encoder, &field, &start);
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(count / lines.lines, 1, 1);
            drop(pass);
            gpu.queue.submit(Some(encoder.finish()));
            let read = |buffer| -> Vec<[f32; 2]> {
                read_buffer(&gpu, buffer, numbers as usize).expect("the device works")
            };
            let mut off: f64 = 0.0;
            for (i, wave) in read(&waves).iter().enumerate().step_by(7) {
                let [k, first] = [i as u32 % long, i as u32 / long * long];
                let mut sum = [0.0, 0.0];
                for n in 0..long {
                    let turn = -TAU * f64::from(k * n % long) / f64::from(long);
                    let (sin, cos) = libm::sincos(turn);
                    let [a, b] = start[(first + n) as usize].map(f64::from);
                    sum[0] += a * cos - b * sin;
                    sum[1] += a * sin + b * cos;
                }
                off = off.max((sum[0] - f64::from(wave[0])).abs());
                off = off.max((sum[1] - f64::from(wave[1])).abs());
            }
            let lost = read(&field)
                .iter()
                .zip(&start)
                .flat_map(|(a, b)| [0, 1].map(|i| (a[i] / long as f32 - b[i]).abs()))
                .fold(0.0, f32::max);
            println!("{count} lines of {long}: off by {off:.1e}, by {lost:.1e} there and back");
            assert!(off < 1e-5 && lost < 5e-7);
        }
    }

    #[test]
    fn turns_there_and_back_keep_the_size() {
        let lines = Lines::new(1024, 1);
        let most = |errors: Vec<f64>| errors.into_iter().fold(0.0, |a: f64, b| a.max(b.abs()));
        let turns = lines.turns().into_iter();
        let turns = most(
            turns
                .map(|[a, b, c, d]| power([a, b]) * power([c, d]) - 1.0)
                .collect(),
        );
        let phases = lines
            .phases(|wave| f64::from(wave * wave) * 0.013)
            .into_iter();
        let phases = most(
            phases
                .map(|turn| power(turn.map(|x| x * 1024.0)) - 1.0)
                .collect(),
        );
        println!("turns are off by {turns:.1e} at most, phases by {phases:.1e}");
        assert!(turns < 6e-8 && phases < 6e-8);
    }

    #[test]
    fn every_wave_has_a_place() {
        for long in [1, 2, 8, 64] {
            let lines = Lines::new(long, 1);
            let mut waves: Vec<i32> = (0..long).map(|place| lines.wave_in(place)).collect();
            waves.sort_unstable();
            let half = long.cast_signed() / 2;
            let first = if long == 1 { 0 } else { -half };
            let expected: Vec<i32> = (first..first + long.cast_signed()).collect();
            assert_eq!(waves, expected);
        }
    }
}
