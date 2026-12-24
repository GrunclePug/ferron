//! The surface once more, on the CPU with `f64` and for every node, without any of the shortcuts.

use ferron_grid::Dim;
use ferron_grid::surface::{Solid, SurfaceSettings};

const NARROW: f64 = 0.8;
const WIDE: f64 = 1.4;
const FAR: f64 = 2.2;
const ALL: f64 = 0.998;

/// Numbers on nodes, along x first.
#[derive(Clone)]
pub struct Nodes {
    pub counts: [usize; 3],
    pub values: Vec<f64>,
}

impl Nodes {
    fn filled(counts: [usize; 3], mut value: impl FnMut([usize; 3]) -> f64) -> Self {
        let mut values = Vec::with_capacity(counts.iter().product());
        for z in 0..counts[2] {
            for y in 0..counts[1] {
                for x in 0..counts[0] {
                    values.push(value([x, y, z]));
                }
            }
        }
        Self { counts, values }
    }

    fn index(&self, at: [usize; 3]) -> usize {
        at[0] + self.counts[0] * (at[1] + self.counts[1] * at[2])
    }

    pub fn get(&self, at: [usize; 3]) -> f64 {
        self.values[self.index(at)]
    }

    /// The number `way` nodes further along an axis, if there is a node.
    fn beside(&self, mut at: [usize; 3], axis: usize, way: i64) -> Option<f64> {
        at[axis] = usize::try_from(at[axis] as i64 + way).ok()?;
        (at[axis] < self.counts[axis]).then(|| self.get(at))
    }
}

/// How much of a quadratic B-spline is on the outer side of something `d` away.
fn share(d: f64) -> f64 {
    let far = d.abs().min(1.5);
    let outside = if far < 0.5 {
        0.5 + 0.75 * far - far * far * far / 3.0
    } else {
        1.0 - (1.5 - far) * (1.5 - far) * (1.5 - far) / 6.0
    };
    if d < 0.0 { 1.0 - outside } else { outside }
}

/// Newton's method for how many widths from the middle a share of a normal distribution ends.
fn widths(share: f64) -> f64 {
    let normal = |x: f64| 0.5 * libm::erf(x / std::f64::consts::SQRT_2);
    if share.abs() >= normal(FAR) {
        return FAR.copysign(share);
    }
    let mut x = 0.0;
    for _ in 0..50 {
        let slope = libm::exp(-0.5 * x * x) / (2.0 * std::f64::consts::PI).sqrt();
        x += ((share - normal(x)) / slope).clamp(-0.5, 0.5);
    }
    x
}

fn smoothstep(low: f64, high: f64, x: f64) -> f64 {
    let t = ((x - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The weights of a blur for nodes 0, 1, 2 and so on away, and how wide the field gets, in nodes.
fn kernel(width: f64) -> (Vec<f64>, f64) {
    let left = (width * width - 0.25).max(0.0);
    let pairs = ((2.7 * left.sqrt()).ceil() as usize).min(12);
    let mut weights: Vec<f64> = (0..=pairs)
        .map(|k| match k {
            0 => 1.0,
            _ => libm::exp(-0.5 * (k * k) as f64 / left),
        })
        .collect();
    let total = 2.0 * weights.iter().sum::<f64>() - 1.0;
    for weight in &mut weights {
        *weight /= total;
    }
    let spread = weights.iter().enumerate();
    let spread: f64 = spread
        .map(|(k, weight)| 2.0 * weight * (k * k) as f64)
        .sum();
    (weights, (0.25 + spread).sqrt())
}

/// Blur along all axes. Beyond the grid is `other`.
fn blur<D: Dim>(nodes: &Nodes, weights: &[f64], other: f64) -> Nodes {
    let mut nodes = nodes.clone();
    for axis in 0..D::AXES {
        nodes = Nodes::filled(nodes.counts, |at| {
            let sum = weights.iter().enumerate().map(|(k, weight)| {
                let there = |way| nodes.beside(at, axis, way).unwrap_or(other);
                let k = k as i64;
                weight
                    * if k == 0 {
                        there(0)
                    } else {
                        there(-k) + there(k)
                    }
            });
            sum.sum()
        });
    }
    nodes
}

fn distance_to<D: Dim>(solid: &Solid, place: [f64; 3]) -> f64 {
    let away: [f64; 3] = std::array::from_fn(|i| place[i] - f64::from(solid.position[i]));
    let [x, y, z, w] = solid.rotation.map(f64::from);
    // The rows of the matrix that turns back are the columns of the one that turns.
    let columns = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
        ],
        [
            2.0 * (x * y - w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x),
        ],
        [
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    let q: Vec<f64> = (0..D::AXES)
        .map(|i| {
            let at: f64 = (0..3).map(|j| columns[i][j] * away[j]).sum();
            at.abs() - f64::from(solid.half[i])
        })
        .collect();
    let outside: f64 = q.iter().map(|q| q.max(0.0) * q.max(0.0)).sum();
    let inside = q.iter().copied().fold(f64::MIN, f64::max).min(0.0);
    outside.sqrt() + inside - f64::from(solid.radius)
}

/// The distances for particles at `places`.
pub fn surface<D: Dim>(settings: &SurfaceSettings<D>, places: &[[f64; 3]]) -> Nodes {
    let counts = std::array::from_fn(|axis| match axis {
        _ if axis < D::AXES => settings.nodes[axis] as usize,
        _ => 1,
    });
    let step = f64::from(settings.step);
    let spacing = f64::from(settings.spacing);
    let place_of = |at: [usize; 3]| -> [f64; 3] {
        std::array::from_fn(|axis| match axis {
            _ if axis < D::AXES => f64::from(settings.lower[axis]) + at[axis] as f64 * step,
            _ => 0.0,
        })
    };
    // Positive outside of the walls and solids.
    let walls = |place: [f64; 3]| -> Vec<f64> {
        (0..D::AXES)
            .flat_map(|axis| {
                let [low, high] = settings.walls[axis].map(|wall| wall.map(f64::from));
                let low = low.map(|low| place[axis] - low);
                [low, high.map(|high| high - place[axis])]
            })
            .flatten()
            .collect()
    };
    let solids = |place: [f64; 3]| {
        let all = settings.solids.iter();
        all.map(|solid| distance_to::<D>(solid, place))
            .fold(f64::INFINITY, f64::min)
    };

    let mut full = Nodes::filled(counts, |_| 0.0);
    for place in places {
        let at: Vec<f64> = (0..D::AXES)
            .map(|axis| (place[axis] - f64::from(settings.lower[axis])) / step)
            .collect();
        let weight = |axis: usize, node: f64| {
            let d = (at[axis] - node).abs();
            match d {
                ..0.5 => 0.75 - d * d,
                0.5..1.5 => 0.5 * (1.5 - d) * (1.5 - d),
                _ => 0.0,
            }
        };
        for k in 0..3_i32.pow(D::AXES as u32) {
            let to = [k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1];
            let mut node = [0; 3];
            let mut amount = libm::pow(spacing / step, D::AXES as f64);
            let mut inside = true;
            for axis in 0..D::AXES {
                let along = libm::floor(at[axis] + 0.5) + f64::from(to[axis]);
                inside &= along >= 0.0 && along < counts[axis] as f64;
                node[axis] = along.max(0.0) as usize;
                amount *= weight(axis, along);
            }
            if inside {
                let index = full.index(node);
                full.values[index] += amount;
            }
        }
    }
    let unknown = Nodes::filled(counts, |at| {
        let place = place_of(at);
        let known: f64 = walls(place).iter().map(|d| share(d / step)).product();
        1.0 - known * share(solids(place) / step)
    });

    // Fields as distances, with nothing for nodes that nobody knows anything about.
    let field = |full: &Nodes, unknown: &Nodes, width: f64| {
        let (weights, wide) = kernel(width * spacing / step);
        let full = blur::<D>(full, &weights, 0.0);
        let unknown = blur::<D>(unknown, &weights, 1.0);
        let away = Nodes::filled(counts, |at| {
            let rest = 1.0 - unknown.get(at);
            if rest < 1.0 - ALL {
                f64::NAN
            } else {
                wide * step * widths(0.5 - (full.get(at) / rest).min(1.0))
            }
        });
        (away, unknown, wide * step)
    };
    let (narrow, around, narrow_width) = field(&full, &unknown, NARROW);
    let sure = Nodes::filled(counts, |at| {
        if narrow.get(at).is_nan() {
            return 0.0;
        }
        smoothstep(1.0 - ALL, 0.05, 1.0 - around.get(at))
    });
    let soaked = Nodes::filled(counts, |at| {
        let wet = smoothstep(-0.6745, 0.6745, -narrow.get(at) / narrow_width);
        full.get(at)
            + if sure.get(at) > 0.0 {
                sure.get(at) * unknown.get(at) * wet
            } else {
                0.0
            }
    });
    let still_unknown = Nodes::filled(counts, |at| unknown.get(at) * (1.0 - sure.get(at)));
    let (wide, _, wide_width) = field(&soaked, &still_unknown, WIDE);

    let sharp = |field: &Nodes, width: f64| {
        Nodes::filled(counts, |at| {
            let own = if field.get(at).is_nan() {
                FAR * width
            } else {
                field.get(at)
            };
            let slopes = (0..D::AXES).flat_map(|axis| [(axis, -1), (axis, 1)]);
            let slopes = slopes.filter_map(|(axis, way)| field.beside(at, axis, way));
            let slopes = slopes.filter(|there| !there.is_nan());
            let bend: f64 = slopes.map(|there| there - own).sum();
            let bend = (bend / (step * step)).clamp(-1.5 / width, 1.5 / width);
            own - (0.5 * width * width + step * step / 12.0) * bend
        })
    };
    let narrow = sharp(&narrow, narrow_width);
    let wide = sharp(&wide, wide_width);
    let limit = 0.6 * spacing;
    let joined = Nodes::filled(counts, |at| {
        let detail = wide.get(at).clamp(-limit, limit) - narrow.get(at).clamp(-limit, limit);
        let noise = 0.1 * spacing * (1.0 + 4.0 * around.get(at));
        wide.get(at) - detail * smoothstep(noise, 4.0 * noise, detail.abs())
    });

    let mut distances = joined.clone();
    let small = [0.564_189_583_5, 0.620_350_490_9][D::AXES - 2] * spacing;
    let ball = small + (D::AXES - 1) as f64 / 12.0 * step * step / small;
    for place in places {
        let at: [f64; 3] = std::array::from_fn(|axis| match axis {
            _ if axis < D::AXES => (place[axis] - f64::from(settings.lower[axis])) / step,
            _ => 0.0,
        });
        if (0..D::AXES).any(|axis| at[axis] < 0.0 || at[axis] > (counts[axis] - 1) as f64) {
            continue;
        }
        let mut here = 0.0;
        for corner in 0..1 << D::AXES {
            let mut weight = 1.0;
            let mut node = [0; 3];
            for axis in 0..D::AXES {
                let first = libm::floor(at[axis]);
                let next = corner >> axis & 1;
                weight *= if next == 1 {
                    at[axis] - first
                } else {
                    1.0 - (at[axis] - first)
                };
                node[axis] = (first as usize + next).min(counts[axis] - 1);
            }
            here += weight * joined.get(node);
        }
        let radius = ((here / spacing + 0.35) / 0.45).clamp(0.0, 1.0) * ball;
        if radius == 0.0 {
            continue;
        }
        let wide = radius / step + 2.0;
        for z in 0..counts[2] {
            for y in 0..counts[1] {
                for x in 0..counts[0] {
                    let node = [x, y, z];
                    let close =
                        (0..D::AXES).all(|axis| (node[axis] as f64 - at[axis]).abs() <= wide);
                    if close {
                        let away =
                            (0..3).map(|i| (node[i] as f64 - at[i]) * (node[i] as f64 - at[i]));
                        let away = away.sum::<f64>().sqrt() * step - radius;
                        let index = distances.index(node);
                        distances.values[index] = distances.values[index].min(away);
                    }
                }
            }
        }
    }

    let cut = 3.0 * step;
    Nodes::filled(counts, |at| {
        let place = place_of(at);
        let out = walls(place).into_iter().fold(solids(place), f64::min);
        distances
            .get(at)
            .max(-out - f64::from(settings.overlap))
            .clamp(-cut, cut)
    })
}
