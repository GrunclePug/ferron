//! A device, numbers to start from, and a plain version of the staggered grid to compare with.

use std::f64::consts::TAU;

use ferron_core::Rng;
use ferron_gpu::{GpuContext, read_buffer};

pub fn lavapipe() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// Record something and submit it.
pub fn submit(gpu: &GpuContext, record: impl FnOnce(&mut wgpu::CommandEncoder)) {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    record(&mut encoder);
    gpu.queue.submit(Some(encoder.finish()));
}

pub fn read(gpu: &GpuContext, buffer: &wgpu::Buffer, first: usize, len: usize) -> Vec<f64> {
    let values: Vec<f32> = read_buffer(gpu, buffer, first + len).expect("read the values");
    values[first..].iter().copied().map(f64::from).collect()
}

/// Numbers from -1 to 1.
pub fn noise(seed: u64, len: usize) -> Vec<f32> {
    let mut rng = Rng::new(seed, 0);
    (0..len).map(|_| rng.next_f32() * 2.0 - 1.0).collect()
}

/// The largest difference, and the largest value.
pub fn worst(a: &[f64], b: &[f64]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let off = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    let most = a.iter().map(|a| a.abs());
    (off.fold(0.0, f64::max), most.fold(0.0, f64::max))
}

/// How strong a frequency is in evenly spaced samples of a steady tone, and its phase in radians.
/// The samples should cover whole periods.
pub fn tone(samples: &[f64], turns_each: f64) -> (f64, f64) {
    let (mut real, mut imaginary) = (0.0, 0.0);
    for (i, sample) in samples.iter().enumerate() {
        let (sin, cos) = libm::sincos(TAU * turns_each * i as f64);
        real += sample * cos;
        imaginary += sample * sin;
    }
    let scale = 2.0 / samples.len() as f64;
    let (real, imaginary) = (real * scale, imaginary * scale);
    (libm::hypot(real, imaginary), libm::atan2(real, imaginary))
}

/// One line of cells, for slopes the slow and obvious way: the line is cut into pieces at its
/// walls, and each piece goes on forever as if there were mirrors at its ends.
pub struct Line {
    /// Whether the lower face of each cell is a wall.
    pub walls: Vec<bool>,
    pub wraps: bool,
}

impl Line {
    /// The pieces, each as the numbers of its cells. A closed ring without walls has none.
    fn pieces(&self) -> Vec<Vec<usize>> {
        let len = self.walls.len();
        let mut starts: Vec<usize> = (0..len).filter(|&i| self.walls[i]).collect();
        if !self.wraps && starts.first() != Some(&0) {
            starts.insert(0, 0);
        }
        (0..starts.len())
            .map(|i| {
                let from = starts[i];
                let to = match starts.get(i + 1) {
                    Some(to) => *to,
                    None if self.wraps => len + starts[0],
                    None => len,
                };
                (from..to).map(|cell| cell % len).collect()
            })
            .collect()
    }

    /// Slopes in the middle of each cell of values on the lower faces.
    pub fn of_faces(&self, values: &[f64], weights: &[f64]) -> Vec<f64> {
        let len = values.len() as isize;
        let mut slopes = vec![0.0; values.len()];
        if self.wraps && !self.walls.contains(&true) {
            for (i, slope) in slopes.iter_mut().enumerate() {
                let at = |j: isize| values[(i as isize + j).rem_euclid(len) as usize];
                for (j, weight) in weights.iter().enumerate() {
                    *slope += weight * (at(j as isize + 1) - at(-(j as isize)));
                }
            }
            return slopes;
        }
        for piece in self.pieces() {
            let many = piece.len() as isize;
            // Odd around both ends.
            let at = |j: isize| {
                let j = j.rem_euclid(2 * many);
                match j {
                    0 => 0.0,
                    j if j == many => 0.0,
                    j if j < many => values[piece[j as usize]],
                    j => -values[piece[(2 * many - j) as usize]],
                }
            };
            for (i, &cell) in piece.iter().enumerate() {
                let i = i as isize;
                for (j, weight) in weights.iter().enumerate() {
                    let j = j as isize;
                    slopes[cell] += weight * (at(i + j + 1) - at(i - j));
                }
            }
        }
        slopes
    }

    /// Slopes on the lower faces of values in the middles. On walls they don't matter.
    pub fn of_middles(&self, values: &[f64], weights: &[f64]) -> Vec<f64> {
        let len = values.len() as isize;
        let mut slopes = vec![0.0; values.len()];
        if self.wraps && !self.walls.contains(&true) {
            for (i, slope) in slopes.iter_mut().enumerate() {
                let at = |j: isize| values[(i as isize + j).rem_euclid(len) as usize];
                for (j, weight) in weights.iter().enumerate() {
                    *slope += weight * (at(j as isize) - at(-(j as isize) - 1));
                }
            }
            return slopes;
        }
        for piece in self.pieces() {
            let many = piece.len() as isize;
            let at = |j: isize| {
                let j = j.rem_euclid(2 * many);
                values[piece[j.min(2 * many - 1 - j) as usize]]
            };
            for (i, &cell) in piece.iter().enumerate().skip(1) {
                let i = i as isize;
                for (j, weight) in weights.iter().enumerate() {
                    let j = j as isize;
                    slopes[cell] += weight * (at(i + j) - at(i - j - 1));
                }
            }
        }
        slopes
    }
}

/// Do something with every line of a grid along an axis. `f` gets the numbers of its cells.
pub fn lines(size: [usize; 3], axis: usize, mut f: impl FnMut(&[usize])) {
    let strides = [1, size[0], size[0] * size[1]];
    let [a, b] = [(axis + 1) % 3, (axis + 2) % 3];
    for j in 0..size[b] {
        for i in 0..size[a] {
            let first = i * strides[a] + j * strides[b];
            let cells: Vec<usize> = (0..size[axis]).map(|k| first + k * strides[axis]).collect();
            f(&cells);
        }
    }
}
