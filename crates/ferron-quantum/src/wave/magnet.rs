//! Magnetic fields. A charge that moves turns its phase by the vector potential along its way.
//!
//! Along one axis, a vector potential can be taken away by turning the phase of each cell. So a step
//! along an axis is: turn, move without a field, turn back. This is exact for each axis, and it
//! keeps the total chance.

use std::f64::consts::PI;

/// A thin coil, seen along its axis. There is no field around it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tube {
    /// Where it goes through the plane of x and y.
    pub at: [f64; 2],
    /// How wide the bell curve of its field is: one standard deviation.
    pub radius: f64,
    /// Its flux, as the angle by which it turns the phase of a charge that goes around it once.
    pub flux: f64,
}

/// Which of all vector potentials with the same field is used. Nothing that can be measured depends
/// on it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Gauge {
    /// It goes around in circles.
    #[default]
    Round,
    /// It only points along x.
    Straight,
}

/// All magnetic fields, in units in which charge and Planck's constant are 1.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Magnet {
    /// A field that is the same everywhere. In a flat world only the part along z counts.
    pub field: [f64; 3],
    /// Coils along z.
    pub tubes: Vec<Tube>,
    /// The vector potential for them.
    pub gauge: Gauge,
}

impl Magnet {
    /// Whether there is no field at all.
    pub fn is_off(&self) -> bool {
        self.field == [0.0; 3] && self.tubes.iter().all(|tube| tube.flux == 0.0)
    }

    /// The integral of the vector potential along an axis from the middle plane to a place, which
    /// is the angle that a step along this axis has to take away.
    pub fn angle(&self, axis: usize, at: [f64; 3]) -> f64 {
        let [x, y, z] = at;
        let [bx, by, bz] = self.field;
        let steady = match (self.gauge, axis) {
            // Half of the field times the place.
            (Gauge::Round, 0) => 0.5 * (by * z - bz * y) * x,
            (Gauge::Round, 1) => 0.5 * (bz * x - bx * z) * y,
            (Gauge::Round, _) => 0.5 * (bx * y - by * x) * z,
            (Gauge::Straight, 0) => (by * z - bz * y) * x,
            // A field along x needs another direction.
            (Gauge::Straight, 1) => -bx * z * y,
            (Gauge::Straight, _) => 0.0,
        };
        let tubes: f64 = self
            .tubes
            .iter()
            .map(|tube| {
                let [u, v] = [x - tube.at[0], y - tube.at[1]];
                match (self.gauge, axis) {
                    (Gauge::Round, 0) => -tube.flux * swept(v, -tube.at[0], u, tube.radius),
                    (Gauge::Round, 1) => tube.flux * swept(u, -tube.at[1], v, tube.radius),
                    (Gauge::Straight, 0) => {
                        // All flux below this row, up to this column.
                        let below = part_of_bell(v / tube.radius);
                        let left = part_of_bell(u / tube.radius);
                        let start = part_of_bell(-tube.at[0] / tube.radius);
                        -tube.flux * below * (left - start)
                    }
                    _ => 0.0,
                }
            })
            .sum();
        steady + tubes
    }
}

/// The part of a bell curve that is below a place, in standard deviations.
fn part_of_bell(place: f64) -> f64 {
    0.5 * libm::erfc(-place * std::f64::consts::FRAC_1_SQRT_2)
}

/// The integral of the round vector potential of a coil with a flux of 1 along a line that misses
/// its middle by `beside`, from one place to another.
fn swept(beside: f64, from: f64, to: f64, radius: f64) -> f64 {
    if beside == 0.0 {
        return 0.0;
    }
    // The angle that the line covers, less what is missing inside of the coil.
    let angle = libm::atan2(to, beside.abs()) - libm::atan2(from, beside.abs());
    let whole = angle * beside.signum() / (2.0 * PI);
    // The part inside falls off as a bell curve, so eight standard deviations are enough.
    let reach = 8.0 * radius;
    if beside.abs() > reach {
        return whole;
    }
    let inside = |x: f64| {
        let square = x * x + beside * beside;
        libm::exp(-0.5 * square / (radius * radius)) / square
    };
    let bound = |x: f64| x.clamp(-reach, reach);
    // Near the middle this is a sharp peak, which takes finer steps.
    let missing = steps(&inside, bound(from), bound(to), beside.abs().min(radius));
    whole - beside * missing / (2.0 * PI)
}

/// An integral by Gauss's rule with five points, in pieces that get longer away from 0.
fn steps(value: &impl Fn(f64) -> f64, from: f64, to: f64, finest: f64) -> f64 {
    if from > to {
        return -steps(value, to, from, finest);
    }
    const PLACES: [f64; 3] = [0.0, 0.538_469_310_105_683_1, 0.906_179_845_938_664];
    const WEIGHTS: [f64; 3] = [
        0.568_888_888_888_888_9,
        0.478_628_670_499_366_5,
        0.236_926_885_056_189_1,
    ];
    let mut sum = 0.0;
    let mut start = from;
    while start < to {
        let long = 0.5 * finest.max(start.abs().min((start + 0.5 * finest).abs()));
        let end = (start + long).min(to);
        let [middle, half] = [0.5 * (start + end), 0.5 * (end - start)];
        for (place, weight) in PLACES.into_iter().zip(WEIGHTS) {
            let pair = if place == 0.0 {
                value(middle)
            } else {
                value(middle - half * place) + value(middle + half * place)
            };
            sum += half * weight * pair;
        }
        start = end;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The turn around a small square is the flux in it, in both gauges.
    #[test]
    fn the_turn_around_a_square_is_its_flux() {
        let tube = Tube {
            at: [0.7, -0.4],
            radius: 0.8,
            flux: 2.3,
        };
        for gauge in [Gauge::Round, Gauge::Straight] {
            let magnet = Magnet {
                field: [0.0, 0.0, 0.3],
                tubes: vec![tube],
                gauge,
            };
            let mut worst: f64 = 0.0;
            for (left, low, side) in [
                (0.5, -1.0, 0.4),
                (-3.0, -3.5, 7.0),
                (2.0, 2.0, 1.0),
                (-1.0, -0.9, 0.3),
            ] {
                let [right, high] = [left + side, low + side];
                let along = |axis, a, b| magnet.angle(axis, b) - magnet.angle(axis, a);
                let [a, b, c, d] = [[left, low], [right, low], [right, high], [left, high]]
                    .map(|[x, y]| [x, y, 0.0]);
                let turn = along(0, a, b) + along(1, b, c) + along(0, c, d) + along(1, d, a);
                let part = |from: f64, to: f64, middle: f64| {
                    part_of_bell((to - middle) / tube.radius)
                        - part_of_bell((from - middle) / tube.radius)
                };
                let inside = part(left, right, tube.at[0]) * part(low, high, tube.at[1]);
                let expected = 0.3 * side * side + tube.flux * inside;
                worst = worst.max((turn - expected).abs());
            }
            println!("{gauge:?}: the turn is off by {worst:.1e}");
            assert!(worst < 1e-6);
        }
    }
}
