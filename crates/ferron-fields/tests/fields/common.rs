//! A device, numbers to start from, and a plain version of the staggered grid to compare with.

use std::f64::consts::TAU;

use ferron_core::Rng;
use ferron_fields::{Dim, Map};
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

/// How many cells there are along each of three axes.
pub fn sizes<D: Dim>(map: &Map<D>) -> [usize; 3] {
    std::array::from_fn(|axis| {
        if axis < D::AXES {
            map.size()[axis] as usize
        } else {
            1
        }
    })
}

/// Numbers from -1 to 1.
pub fn noise(seed: u64, len: usize) -> Vec<f32> {
    let mut rng = Rng::new(seed, 0);
    (0..len).map(|_| rng.next_f32() * 2.0 - 1.0).collect()
}

/// What has to be equal within `limit`, as a part of the second.
pub fn close(name: &str, got: f64, expected: f64, limit: f64) {
    let off = got / expected - 1.0;
    println!(
        "{name}: {got:.5}, {expected:.5} expected, off by {:.2}%",
        100.0 * off
    );
    assert!(off.abs() < limit, "{name}: {got} {expected}");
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

/// The parts of a wave that go up and down the tube, from what two microphones hear that are
/// `apart` waves from each other.
pub fn both_ways(heard: &[(f64, f64)], apart: f64) -> (f64, f64) {
    // p = a exp(-ikx) + b exp(ikx) at x = 0 and at x = d, as complex numbers.
    let complex = |(size, phase): (f64, f64)| {
        let (sin, cos) = libm::sincos(phase);
        [size * cos, size * sin]
    };
    let [p, q] = [complex(heard[0]), complex(heard[1])];
    let (sin, cos) = libm::sincos(TAU * apart);
    let part = |sign: f64| {
        // q - p exp(+-ikd), over 2 sin(kd).
        let real = q[0] - (p[0] * cos - sign * p[1] * sin);
        let imaginary = q[1] - (p[1] * cos + sign * p[0] * sin);
        libm::hypot(real, imaginary) / (2.0 * sin.abs())
    };
    (part(1.0), part(-1.0))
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

/// A complex number, for waves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Complex(pub f64, pub f64);

impl Complex {
    pub fn size(self) -> f64 {
        libm::hypot(self.0, self.1)
    }

    pub fn times(self, factor: f64) -> Self {
        Self(self.0 * factor, self.1 * factor)
    }

    /// `exp(i angle)`
    pub fn turned(angle: f64) -> Self {
        let (sin, cos) = libm::sincos(angle);
        Self(cos, sin)
    }

    pub fn exp(self) -> Self {
        Self::turned(self.1).times(libm::exp(self.0))
    }

    /// The root with an imaginary part that isn't below 0.
    pub fn root(self) -> Self {
        let size = self.size();
        let real = libm::sqrt((size + self.0) / 2.0);
        let imaginary = libm::sqrt((size - self.0).max(0.0) / 2.0);
        Self(real.copysign(self.1), imaginary)
    }
}

impl std::ops::Add for Complex {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0, self.1 + other.1)
    }
}

impl std::ops::Sub for Complex {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        self + other.times(-1.0)
    }
}

impl std::ops::Mul for Complex {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self(
            self.0 * other.0 - self.1 * other.1,
            self.0 * other.1 + self.1 * other.0,
        )
    }
}

impl std::ops::Div for Complex {
    type Output = Self;
    fn div(self, other: Self) -> Self {
        let square = other.0 * other.0 + other.1 * other.1;
        (self * Self(other.0, -other.1)).times(1.0 / square)
    }
}
