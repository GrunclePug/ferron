//! The same method on the CPU: two copies of everything, 64 bits, and matrices for the moments.

use ferron_core::Rng;
use ferron_fluids::air::{Air, Collision, Side, Storage};
use ferron_fluids::{D2, D3, Dim};

use crate::common::{endless, gpu, run};

pub struct Plain {
    axes: usize,
    cells: [usize; 3],
    /// Axes that have walls at both ends, and the velocity of those.
    walls: [Option<[[f64; 3]; 2]>; 3],
    collision: Collision,
    rate: f64,
    push: [f64; 3],
    f: Vec<Vec<f64>>,
}

/// A direction of the lattice, and its share of still air.
fn way(axes: usize, i: usize) -> ([i64; 3], f64) {
    let mut c = [0; 3];
    let (mut rest, mut weight) = (i, 1.0);
    for part in c.iter_mut().take(axes) {
        *part = (rest % 3) as i64 - 1;
        rest /= 3;
        weight *= if *part == 0 { 2.0 / 3.0 } else { 1.0 / 6.0 };
    }
    (c, weight)
}

/// Solve `a x = b`.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for i in 0..n {
        let best = (i..n)
            .max_by(|p, q| a[*p][i].abs().total_cmp(&a[*q][i].abs()))
            .expect("there is a row left");
        a.swap(i, best);
        b.swap(i, best);
        for row in i + 1..n {
            let factor = a[row][i] / a[i][i];
            if factor != 0.0 {
                for column in i..n {
                    a[row][column] -= factor * a[i][column];
                }
                b[row] -= factor * b[i];
            }
        }
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            b[i] -= a[i][j] * b[j];
        }
        b[i] /= a[i][i];
    }
    b
}

impl Plain {
    fn count(&self) -> usize {
        3_usize.pow(self.axes as u32)
    }

    fn density_and_velocity(&self, f: &[f64]) -> (f64, [f64; 3]) {
        let rho: f64 = f.iter().sum();
        let mut u = self.push.map(|push| 0.5 * push);
        for (i, f) in f.iter().enumerate() {
            let (c, _) = way(self.axes, i);
            for axis in 0..3 {
                u[axis] += c[axis] as f64 * f / rho;
            }
        }
        (rho, u)
    }

    /// The product of a parabola for each axis, which has the moments of a bell curve up to the
    /// second.
    fn steady(&self, rho: f64, u: [f64; 3]) -> Vec<f64> {
        (0..self.count())
            .map(|i| {
                let (c, _) = way(self.axes, i);
                (0..self.axes).fold(rho, |all, axis| {
                    let u = u[axis];
                    all * match c[axis] {
                        0 => 2.0 / 3.0 - u * u,
                        c => 0.5 * (1.0 / 3.0 + c as f64 * u + u * u),
                    }
                })
            })
            .collect()
    }

    fn collide(&self, f: &[f64]) -> Vec<f64> {
        let (rho, u) = self.density_and_velocity(f);
        let own: [f64; 3] = std::array::from_fn(|a| u[a] - 0.5 * self.push[a]);
        let calm = self.steady(rho, own);
        let pushed = self.steady(rho, std::array::from_fn(|a| own[a] + self.push[a]));
        let count = self.count();
        match self.collision {
            Collision::OneRate => (0..count)
                .map(|i| f[i] + self.rate * (calm[i] - f[i]) + pushed[i] - calm[i])
                .collect(),
            Collision::TwoRates => {
                let odd_rate = 1.0 / (0.1875 / (1.0 / self.rate - 0.5) + 0.5);
                (0..count)
                    .map(|i| {
                        let o = count - 1 - i;
                        let even = 0.5 * (f[i] + f[o] - calm[i] - calm[o]);
                        let odd = 0.5 * (f[i] - f[o] - calm[i] + calm[o]);
                        f[i] - self.rate * even - odd_rate * odd + pushed[i] - calm[i]
                    })
                    .collect()
            }
            _ => self.collide_moments(f, rho, u),
        }
    }

    /// Moments around the velocity, and back with a matrix.
    fn collide_moments(&self, f: &[f64], rho: f64, u: [f64; 3]) -> Vec<f64> {
        let count = self.count();
        let powers = |p: usize| {
            let (c, _) = way(self.axes, p);
            std::array::from_fn::<_, 3, _>(|a| if a < self.axes { c[a] + 1 } else { 0 })
        };
        let matrix: Vec<Vec<f64>> = (0..count)
            .map(|p| {
                let powers = powers(p);
                (0..count)
                    .map(|i| {
                        let (c, _) = way(self.axes, i);
                        (0..3).fold(1.0, |all, a| {
                            (0..powers[a]).fold(all, |all, _| all * (c[a] as f64 - u[a]))
                        })
                    })
                    .collect()
            })
            .collect();
        let moments: Vec<f64> = matrix
            .iter()
            .map(|row| row.iter().zip(f).map(|(a, b)| a * b).sum())
            .collect();
        let number = |p: &[(usize, i64)]| -> usize {
            // From powers of single axes to the number of a moment.
            p.iter()
                .map(|(axis, power)| *power as usize * 3_usize.pow(*axis as u32))
                .sum()
        };
        // Second moments: the stress goes back with the rate, the trace at once.
        let axes = self.axes;
        let w = self.rate;
        let mut second = [[0.0; 3]; 3];
        let trace: f64 = (0..axes).map(|a| moments[number(&[(a, 2)])]).sum();
        let mean = trace / axes as f64;
        // How the velocity along each axis changes along it.
        let grow: Vec<f64> = (0..axes)
            .map(|a| {
                let own = moments[number(&[(a, 2)])] - mean;
                -1.5 * w * own / rho - 1.5 * (trace - axes as f64 * rho / 3.0) / rho / axes as f64
            })
            .collect();
        let missing: Vec<f64> = (0..axes).map(|a| u[a] * u[a] * grow[a]).collect();
        let missing_mean = missing.iter().sum::<f64>() / axes as f64;
        for a in 0..axes {
            let own = moments[number(&[(a, 2)])] - mean;
            second[a][a] = rho / 3.0 + (1.0 - w) * own
                - 3.0 * rho * (1.0 - 0.5 * w) * (missing[a] - missing_mean)
                - 1.5 * rho * missing_mean;
            for b in 0..axes {
                if a != b {
                    second[a][b] = (1.0 - w) * moments[number(&[(a, 1), (b, 1)])];
                }
            }
        }
        let after: Vec<f64> = (0..count)
            .map(|p| {
                let powers = powers(p);
                let list: Vec<usize> = (0..axes)
                    .flat_map(|a| (0..powers[a]).map(move |_| a))
                    .collect();
                match list.len() {
                    0 => rho,
                    2 => second[list[0]][list[1]],
                    4 | 6 => self.even_moment(&list, rho, &second),
                    _ => {
                        // Half of the push, times 1/3 for each axis that counts twice.
                        let ones: Vec<usize> = (0..axes).filter(|a| powers[*a] == 1).collect();
                        match ones[..] {
                            [a] => {
                                let twos = (list.len() as i32 - 1) / 2;
                                0.5 * rho * self.push[a] * libm::pow(3.0, -f64::from(twos))
                            }
                            _ => 0.0,
                        }
                    }
                }
            })
            .collect();
        solve(matrix, after)
    }

    /// A moment of a bell curve is the sum over all ways to make pairs (Isserlis 1918).
    fn even_moment(&self, list: &[usize], rho: f64, second: &[[f64; 3]; 3]) -> f64 {
        fn pairs(list: &[usize], value: &impl Fn(usize, usize) -> f64) -> f64 {
            let Some((first, rest)) = list.split_first() else {
                return 1.0;
            };
            (0..rest.len())
                .map(|i| {
                    let mut left = rest.to_vec();
                    let other = left.remove(i);
                    value(*first, other) * pairs(&left, value)
                })
                .sum()
        }
        let third = |a: usize, b: usize| if a == b { 1.0 / 3.0 } else { 0.0 };
        rho * match self.collision {
            Collision::CentralMoments => {
                // Each axis for itself: 1/3 for a square.
                (0..self.axes)
                    .map(|a| match list.iter().filter(|b| **b == a).count() {
                        0 => 1.0,
                        2 => 1.0 / 3.0,
                        _ => 0.0,
                    })
                    .product()
            }
            Collision::Regularized => {
                // Only the part of first order in the stress.
                let step = 1e-3;
                let at = |s: f64| {
                    pairs(list, &|a, b| {
                        third(a, b) + s * (second[a][b] / rho - third(a, b))
                    })
                };
                // The sum is a cubic at most, so this is its slope without an error.
                at(0.0)
                    + (8.0 * (at(step) - at(-step)) - (at(2.0 * step) - at(-2.0 * step)))
                        / (12.0 * step)
            }
            _ => pairs(list, &|a, b| second[a][b] / rho),
        }
    }

    fn step(&mut self) {
        let after: Vec<Vec<f64>> = self.f.iter().map(|f| self.collide(f)).collect();
        let [nx, ny, _] = self.cells;
        let last = self.count() - 1;
        for (cell, f) in self.f.iter_mut().enumerate() {
            let at = [cell % nx, cell / nx % ny, cell / nx / ny];
            for (i, f) in f.iter_mut().enumerate() {
                let (c, weight) = way(self.axes, i);
                let mut from = [0; 3];
                let mut wall = None;
                for a in 0..3 {
                    let place = at[a] as i64 - c[a];
                    let cells = self.cells[a] as i64;
                    from[a] = place.rem_euclid(cells) as usize;
                    if let Some(walls) = self.walls[a]
                        && (place < 0 || place >= cells)
                    {
                        wall = Some(walls[usize::from(place >= cells)]);
                    }
                }
                *f = match wall {
                    Some(speed) => {
                        let along: f64 = (0..3).map(|a| c[a] as f64 * speed[a]).sum();
                        after[cell][last - i] + 6.0 * weight * along
                    }
                    None => after[from[0] + nx * (from[1] + ny * from[2])][i],
                };
            }
        }
    }
}

/// The largest difference in velocity between the GPU and the CPU, in cells per step.
fn difference<D: Dim>(cells: D::PerAxis<u32>, collision: Collision, storage: Storage) -> f64 {
    let gpu = gpu();
    let axes = D::AXES;
    let mut rng = Rng::new(3, 0);
    let count: u32 = (0..axes).map(|a| cells[a]).product();
    let speeds: Vec<[f32; 4]> = (0..count)
        .map(|_| std::array::from_fn(|_| (rng.next_f32() - 0.5) * 0.1))
        .collect();
    let mut settings = endless::<D>(cells, 0.05);
    settings.collision = collision;
    settings.storage = storage;
    settings.push = D::vec(|axis| [1e-4, -2e-4, 5e-5][axis]);
    let lid = |axis: usize| if axis == 0 { 0.08 } else { 0.0 };
    settings.sides[1] = [
        Side::Wall {
            velocity: D::vec(|_| 0.0),
        },
        Side::Wall {
            velocity: D::vec(lid),
        },
    ];
    let place = |at: D::Vec| {
        let mut cell = 0;
        for axis in (0..axes).rev() {
            cell = cell * cells[axis] as usize + at[axis] as usize;
        }
        cell
    };
    let start = |at: D::Vec| {
        let speeds = speeds[place(at)];
        (D::vec(|axis| speeds[axis]), speeds[3] * 0.02)
    };
    let mut air = Air::new(&gpu, settings.clone(), 0, start).expect("the settings are fine");

    let mut plain = Plain {
        axes,
        cells: std::array::from_fn(|a| if a < axes { cells[a] as usize } else { 1 }),
        walls: [
            None,
            Some([[0.0; 3], [f64::from(0.08_f32), 0.0, 0.0]]),
            None,
        ],
        collision,
        rate: f64::from(1.0 / (3.0 * settings.viscosity + 0.5)),
        push: std::array::from_fn(|a| {
            if a < axes {
                f64::from(settings.push[a])
            } else {
                0.0
            }
        }),
        f: Vec::new(),
    };
    // The start has a part from the shear, which the CPU gets with the matrix, too.
    let shear = |cell: usize| {
        let mut out = [[0.0; 3]; 3];
        let mut stride = 1;
        for a in 0..axes {
            let n = plain.cells[a];
            let at = cell / stride % n;
            let walls = plain.walls[a].is_some();
            let ends = [(at + n - 1) % n, (at + 1) % n];
            let there = [!walls || at > 0, !walls || at + 1 < n];
            let other = |end: usize| {
                let to = if there[end] { ends[end] } else { at };
                speeds[cell + to * stride - at * stride]
            };
            let apart = f64::from(u8::from(there[0]) + u8::from(there[1]));
            for (b, out) in out[a].iter_mut().enumerate().take(axes) {
                *out = (f64::from(other(1)[b]) - f64::from(other(0)[b])) / apart;
            }
            stride *= n;
        }
        out
    };
    plain.f = (0..count as usize)
        .map(|cell| {
            let rho = 1.0 + 3.0 * f64::from(speeds[cell][3] * 0.02);
            let shear = shear(cell);
            let u: [f64; 3] = std::array::from_fn(|a| {
                if a < axes {
                    f64::from(speeds[cell][a]) - 0.5 * plain.push[a]
                } else {
                    0.0
                }
            });
            let c = -rho / (3.0 * plain.rate);
            let n = plain.count();
            let mut matrix = vec![vec![0.0; n]; n];
            let mut moments = vec![0.0; n];
            for p in 0..n {
                let (power, _) = way(axes, p);
                for (i, out) in matrix[p].iter_mut().enumerate() {
                    let (way, _) = way(axes, i);
                    *out = (0..axes).fold(1.0, |all, a| {
                        (0..=power[a]).fold(all, |all, _| all * (way[a] as f64 - u[a]))
                    });
                }
                let list: Vec<usize> = (0..axes)
                    .flat_map(|a| (0..=power[a]).map(move |_| a))
                    .collect();
                // The bell curve, and what the stress adds to it in first order.
                let mut squares = 0;
                let mut ones = Vec::new();
                for a in 0..axes {
                    match list.iter().filter(|b| **b == a).count() {
                        2 => squares += 1,
                        1 => ones.push(a),
                        _ => {}
                    }
                }
                let third = libm::pow(3.0, -f64::from(squares));
                moments[p] = match ones[..] {
                    [] => {
                        rho * third
                            + (0..axes)
                                .filter(|a| power[*a] == 1)
                                .map(|a| 2.0 * c * third * 3.0 * shear[a][a])
                                .sum::<f64>()
                    }
                    [a, b] => c * third * (shear[a][b] + shear[b][a]),
                    _ => 0.0,
                };
            }
            solve(matrix, moments)
        })
        .collect();

    let steps = 20;
    run(&gpu, &mut air, steps);
    for _ in 0..steps {
        plain.step();
    }
    let flow = air.read_flow(&gpu).expect("the device works");
    let mut most = 0.0_f64;
    for (cell, (velocity, pressure)) in flow.iter().enumerate() {
        let (rho, u) = plain.density_and_velocity(&plain.f[cell]);
        most = most.max((f64::from(*pressure) - (rho - 1.0) / 3.0).abs());
        for a in 0..axes {
            most = most.max((f64::from(velocity[a]) - u[a]).abs());
        }
    }
    most
}

fn compare(collision: Collision, storage: Storage, most: f64) {
    let flat = difference::<D2>([13, 9], collision, storage);
    let deep = difference::<D3>([5, 6, 7], collision, storage);
    println!("{collision:?}, {storage:?}: {flat:.1e} in 2D, {deep:.1e} in 3D");
    assert!(flat < most && deep < most);
}

#[test]
fn one_rate_matches_the_cpu() {
    compare(Collision::OneRate, Storage::Full, 1e-7);
}

#[test]
fn two_rates_match_the_cpu() {
    compare(Collision::TwoRates, Storage::Full, 1e-7);
}

#[test]
fn central_moments_match_the_cpu() {
    compare(Collision::CentralMoments, Storage::Full, 1e-7);
}

#[test]
fn regularized_collisions_match_the_cpu() {
    compare(Collision::Regularized, Storage::Full, 1e-7);
}

#[test]
fn cumulants_match_the_cpu() {
    compare(Collision::Cumulants, Storage::Full, 1e-7);
}

#[test]
fn half_the_bits_stay_close_to_the_cpu() {
    compare(Collision::Cumulants, Storage::Half, 2e-5);
}
