//! Motions that are known exactly, to begin with and to compare with.

use std::f64::consts::PI;

use crate::physics::State;

/// A ring of gas that turns around a black hole and is held up by its pressure, as in Fishbone and
/// Moncrief (1976). It stays as it is as long as it has no field.
///
/// Lengths are for a hole of mass 1, and the largest density is 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Torus {
    /// Of the hole, from -1 to 1.
    pub spin: f64,
    /// Radius of the inner edge.
    pub inner: f64,
    /// Radius of the largest pressure.
    pub densest: f64,
    /// Ratio of the specific heats.
    pub heat_ratio: f64,
}

impl Torus {
    /// The one that many programs were compared with (Porth et al. 2019).
    pub const COMPARED: Self = Self {
        spin: 0.9375,
        inner: 6.0,
        densest: 12.0,
        heat_ratio: 4.0 / 3.0,
    };

    /// `g_tt`, `g_tφ` and `g_φφ`.
    fn metric(&self, r: f64, theta: f64) -> [f64; 3] {
        let (a, s, c) = (self.spin, libm::sin(theta), libm::cos(theta));
        let sigma = r * r + a * a * c * c;
        let pull = 2.0 * r / sigma;
        [
            pull - 1.0,
            -pull * a * s * s,
            s * s * (r * r + a * a + pull * a * a * s * s),
        ]
    }

    /// How fast gas turns that keeps `l = u^t u_φ`, and its `u^t`.
    fn turning(&self, l: f64, r: f64, theta: f64) -> Option<[f64; 2]> {
        let [tt, tp, pp] = self.metric(r, theta);
        let b = pp + 2.0 * l * tp;
        let root = libm::sqrt((b * b - 4.0 * l * pp * (tp + l * tt)).max(0.0));
        let turn = (root - b) / (2.0 * l * pp);
        let square = -(tt + 2.0 * turn * tp + turn * turn * pp);
        (square > 0.0).then(|| [turn, 1.0 / libm::sqrt(square)])
    }

    /// `u^t u_φ` of the whole ring.
    fn kept(&self) -> f64 {
        let r = self.densest;
        let [tt, tp, pp] = self.metric(r, 0.5 * PI);
        let turn = 1.0 / (r * libm::sqrt(r) + self.spin);
        let square = -(tt + 2.0 * turn * tp + turn * turn * pp);
        (tp + turn * pp) / square
    }

    /// The time of a circle at the largest pressure.
    #[must_use]
    pub fn circle(&self) -> f64 {
        2.0 * PI * (self.densest * libm::sqrt(self.densest) + self.spin)
    }

    /// Gas at a radius and an angle from the axis, if the ring reaches there. The speed is `u` as
    /// seen by somebody who falls in along the time slices of Kerr and Schild, in even parts.
    #[must_use]
    pub fn at(&self, r: f64, theta: f64) -> Option<State> {
        if r < self.inner {
            return None;
        }
        let l = self.kept();
        let deep = |r: f64, theta: f64| {
            let [turn, time] = self.turning(l, r, theta)?;
            Some(libm::log(time) - l * turn)
        };
        let edge = deep(self.inner, 0.5 * PI)?;
        let warm = |r, theta| Some(libm::expm1(deep(r, theta)? - edge));
        let (own, most) = (warm(r, theta)?, warm(self.densest, 0.5 * PI)?);
        if own <= 0.0 {
            return None;
        }
        // The heat for each mass is `h - 1 = Γ/(Γ-1) K ρ^(Γ-1)`.
        let less = self.heat_ratio - 1.0;
        let density = libm::pow(own / most, 1.0 / less);
        let pressure = density * own * less / self.heat_ratio;
        let [turn, time] = self.turning(l, r, theta)?;
        let sigma = r * r + libm::pow(self.spin * libm::cos(theta), 2.0);
        let pull = 2.0 * r / sigma;
        Some(State {
            density,
            pressure,
            speed: [
                time * pull / (1.0 + pull),
                0.0,
                time * turn * r * libm::sin(theta),
            ],
            field: [0.0; 3],
        })
    }
}

/// Gas that falls into a black hole that doesn't turn, evenly from all sides (Michel 1972). A field
/// that points to the hole doesn't change it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inflow {
    /// Where the gas gets as fast as sound.
    pub sonic: f64,
    /// Ratio of the specific heats.
    pub heat_ratio: f64,
}

impl Inflow {
    fn numbers(&self) -> [f64; 4] {
        let n = 1.0 / (self.heat_ratio - 1.0);
        let r = self.sonic;
        let speed = libm::sqrt(0.5 / r);
        let sound = speed * speed / (1.0 - 3.0 * speed * speed);
        let warm = n * sound / ((n + 1.0) * (1.0 - n * sound));
        let mass = speed * r * r * libm::pow(warm, n);
        let heavy = 1.0 + (n + 1.0) * warm;
        let energy = heavy * heavy * (1.0 - 2.0 / r + speed * speed);
        [n, warm, mass, energy]
    }

    /// Mass that falls in for each unit of time.
    #[must_use]
    pub fn rate(&self) -> f64 {
        4.0 * PI * self.sonic * self.sonic * libm::sqrt(0.5 / self.sonic)
    }

    /// Gas at a radius, with a density of 1 where it gets as fast as sound. The speed is as in
    /// [`Torus::at`].
    #[must_use]
    pub fn at(&self, r: f64) -> State {
        let [n, sonic, mass, energy] = self.numbers();
        let off = |warm: f64| {
            let heavy = 1.0 + (n + 1.0) * warm;
            let speed = mass / (r * r * libm::pow(warm, n));
            heavy * heavy * (1.0 - 2.0 / r + speed * speed) - energy
        };
        // Between the coldest and the hottest there are two answers, with the least in between.
        let (mut low, mut high) = (1e-9, 10.0 * sonic + 1.0);
        for _ in 0..200 {
            let step = (high - low) / 3.0;
            if off(low + step) < off(high - step) {
                high -= step;
            } else {
                low += step;
            }
        }
        let least = 0.5 * (low + high);
        // Faster than sound inside, slower outside.
        let (mut a, mut b) = if r < self.sonic {
            (least * 1e-6, least)
        } else {
            (1e3 * least, least)
        };
        for _ in 0..200 {
            let middle = 0.5 * (a + b);
            if off(middle) > 0.0 {
                a = middle;
            } else {
                b = middle;
            }
        }
        let warm = 0.5 * (a + b);
        let u = -mass / (r * r * libm::pow(warm, n));
        let pull = 2.0 / r;
        let time =
            (1.0 + (1.0 + pull) * u * u) / (libm::sqrt((u * u + 1.0 - pull).max(0.0)) - pull * u);
        let density = libm::pow(warm / sonic, n);
        State {
            density,
            pressure: density * warm,
            speed: [u + time * pull / (1.0 + pull), 0.0, 0.0],
            field: [0.0; 3],
        }
    }
}
