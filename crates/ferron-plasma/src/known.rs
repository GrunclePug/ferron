//! Motions that are known exactly, to begin with and to compare with.

use std::f64::consts::PI;

use ferron_core::random_at;

use crate::hole::Space;
use crate::physics::{State, dot};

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

/// How a field begins in a ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spread {
    /// Loops along lines of the same density, `ρ - 0.2`, as in Porth et al. (2019). The hole gets
    /// little field.
    Weak,
    /// Much further out, `ρ (r/r_in)³ sin³θ exp(-r/400) - 0.2`, for rings that begin at about 20.
    /// The hole gets so much field that it holds the gas back (Tchekhovskoy et al. 2011).
    Strong,
}

/// Loops of field in a [`Torus`], as a potential for [`Start::potential`](crate::Start::potential).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Loops {
    ring: Torus,
    spread: Spread,
    scale: f64,
}

impl Loops {
    /// So strong that the largest pressure of the gas is `beta` times the largest one of the field.
    #[must_use]
    pub fn new(ring: Torus, spread: Spread, beta: f64) -> Self {
        let mut own = Self {
            ring,
            spread,
            scale: 1.0,
        };
        let mut most = [0.0_f64; 2];
        for i in 0..400 {
            let r = ring.inner * libm::pow(20.0, f64::from(i) / 400.0);
            for j in 0..=80 {
                let theta = 0.5 * PI + f64::from(j - 40) / 40.0;
                let Some(gas) = ring.at(r, theta) else {
                    continue;
                };
                most[0] = most[0].max(gas.pressure);
                most[1] = most[1].max(0.5 * own.square(r, theta, &gas));
            }
        }
        own.scale = libm::sqrt(most[0] / (beta * most[1].max(1e-300)));
        own
    }

    fn around(&self, r: f64, theta: f64) -> f64 {
        let density = self.ring.at(r, theta).map_or(0.0, |gas| gas.density);
        let more = match self.spread {
            Spread::Weak => 1.0,
            Spread::Strong => {
                libm::pow(r / self.ring.inner * libm::sin(theta), 3.0) * libm::exp(-r / 400.0)
            }
        };
        self.scale * (density * more - 0.2).max(0.0)
    }

    /// `b²` there.
    fn square(&self, r: f64, theta: f64, gas: &State) -> f64 {
        let (dr, dt) = (1e-4 * r, 1e-4);
        let grow_r = (self.around(r + dr, theta) - self.around(r - dr, theta)) / (2.0 * dr);
        let grow_t = (self.around(r, theta + dt) - self.around(r, theta - dt)) / (2.0 * dt);
        let (sin, cos) = (libm::sin(theta), libm::cos(theta));
        let space = Space::<f64>::new(self.ring.spin, r, sin, cos);
        let volume = space.volume * sin;
        let field = space.local(0, [grow_t / volume, -r * grow_r / volume, 0.0]);
        let speed = space.local(0, gas.speed);
        let time = dot(speed, field);
        (dot(field, field) + time * time) / (1.0 + dot(speed, speed))
    }

    /// The potential at a radius, an angle from the axis and one around it.
    #[must_use]
    pub fn at(&self, [r, theta, _]: [f64; 3]) -> [f64; 3] {
        [0.0, 0.0, self.around(r, theta)]
    }
}

/// A number from -0.5 to 0.5 that looks random and is always the same for a place and a seed.
#[must_use]
pub fn noise(at: [f64; 3], seed: u32) -> f64 {
    let [x, y, z] = at.map(|part| (part as f32).to_bits());
    let [number, _] = random_at([seed, x], [y, z]);
    f64::from(number) / f64::from(u32::MAX) - 0.5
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

/// Kinds of small waves in magnetised gas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ripple {
    /// Sound, with the field pushed together where the gas is.
    Fast,
    /// The field bends, and nothing gets denser.
    Turning,
    /// Sound, with less field where the gas is.
    Slow,
    /// Warm and cold gas at the same pressure, which stands still.
    Entropy,
}

/// How fast a small wave goes along x through slow gas, and what it changes for each part of the
/// density (or of the speed for [`Ripple::Turning`]).
#[must_use]
pub fn ripple(kind: Ripple, gas: &State, heat_ratio: f64) -> (f64, State) {
    let rho = gas.density;
    let [bx, by, bz] = gas.field;
    let across = by * by + bz * bz;
    let sound = heat_ratio * gas.pressure / rho;
    let all = sound + (bx * bx + across) / rho;
    let root = libm::sqrt((all * all - 4.0 * sound * bx * bx / rho).max(0.0));
    let square = match kind {
        Ripple::Fast => 0.5 * (all + root),
        Ripple::Slow => 2.0 * sound * bx * bx / rho / (all + root),
        Ripple::Turning => {
            let long = libm::sqrt(across);
            let [y, z] = [-bz / long, by / long];
            let back = -libm::copysign(libm::sqrt(rho), bx);
            let change = State {
                speed: [0.0, y, z],
                field: [0.0, back * y, back * z],
                ..State::default()
            };
            return (libm::fabs(bx) / libm::sqrt(rho), change);
        }
        Ripple::Entropy => {
            let change = State {
                density: rho,
                ..State::default()
            };
            return (0.0, change);
        }
    };
    let speed = libm::sqrt(square);
    let bend = rho * square / (rho * square - bx * bx);
    let change = State {
        density: rho,
        pressure: rho * sound,
        speed: [
            speed,
            -bx * by * bend / (rho * speed),
            -bx * bz * bend / (rho * speed),
        ],
        field: [0.0, by * bend, bz * bend],
    };
    (speed, change)
}

/// How fast small motions of a turning disk grow where a field goes through it (Balbus and Hawley
/// 1991): the growth rate by the time, for waves up and down with `wave` radians for each length.
/// It is 0 where the field is so strong or the waves so short that nothing grows.
#[must_use]
pub fn disk_growth(spin: f64, shear: f64, alfven: f64, wave: f64) -> f64 {
    let bend = wave * wave * alfven * alfven;
    let swing = 2.0 * (2.0 - shear) * spin * spin;
    let b = swing + 2.0 * bend;
    let c = bend * (bend - 2.0 * shear * spin * spin);
    let square = 0.5 * (b - libm::sqrt(b * b - 4.0 * c));
    libm::sqrt((-square).max(0.0))
}

/// Fast gas that is let go between two halves of a tube, without a field across it (Martí and
/// Müller 1994). A field along the tube changes nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FastTube {
    /// Density and pressure to the left, where the pressure is larger.
    pub left: [f64; 2],
    /// The same to the right.
    pub right: [f64; 2],
    /// Ratio of the specific heats.
    pub heat_ratio: f64,
}

impl FastTube {
    fn sound(&self, [density, pressure]: [f64; 2]) -> f64 {
        let ratio = self.heat_ratio;
        libm::sqrt(ratio * pressure / (density + ratio / (ratio - 1.0) * pressure))
    }

    /// Density and speed of gas from the left that has expanded to a pressure.
    fn expanded(&self, pressure: f64) -> [f64; 2] {
        let ratio = self.heat_ratio;
        let density = self.left[0] * libm::pow(pressure / self.left[1], 1.0 / ratio);
        let root = libm::sqrt(ratio - 1.0);
        let part = |c: f64| (root + c) / (root - c);
        let from = part(self.sound(self.left)) / part(self.sound([density, pressure]));
        let whole = libm::pow(from, 2.0 / root);
        [density, (whole - 1.0) / (whole + 1.0)]
    }

    /// Density and speed of gas from the right that a shock has pushed to a pressure, and the speed
    /// of that shock.
    fn pushed(&self, pressure: f64) -> [f64; 3] {
        let ratio = self.heat_ratio;
        let [d, p] = self.right;
        let heat = ratio / (ratio - 1.0);
        let h = 1.0 + heat * p / d;
        // Taub's relation is a quadratic equation for the heat of the gas behind.
        let less = pressure - p;
        let a = 1.0 - less / (heat * pressure);
        let b = less / (heat * pressure);
        let c = -(h * h + h * less / d);
        let h2 = (libm::sqrt(b * b - 4.0 * a * c) - b) / (2.0 * a);
        let density = heat * pressure / (h2 - 1.0);
        let through = libm::sqrt(less / (h / d - h2 / density));
        // Speed of the shock into gas at rest.
        let wave = through / libm::sqrt(d * d + through * through);
        let gamma = 1.0 / libm::sqrt(1.0 - wave * wave);
        let speed = less * gamma / through / (h + less / d);
        [density, speed, wave]
    }

    /// Gas at `x / t`, if both halves met at 0.
    #[must_use]
    pub fn at(&self, place: f64) -> State {
        let (mut low, mut high) = (self.right[1], self.left[1]);
        for _ in 0..200 {
            let middle = 0.5 * (low + high);
            if self.expanded(middle)[1] > self.pushed(middle)[1] {
                low = middle;
            } else {
                high = middle;
            }
        }
        let between = 0.5 * (low + high);
        let make = |density: f64, pressure: f64, v: f64| State {
            density,
            pressure,
            speed: [v / libm::sqrt(1.0 - v * v), 0.0, 0.0],
            field: [0.0; 3],
        };
        let [density, speed, wave] = self.pushed(between);
        if place > wave {
            return make(self.right[0], self.right[1], 0.0);
        }
        if place > speed {
            return make(density, between, speed);
        }
        // How fast the back of a piece of the fan goes.
        let back = |pressure: f64| {
            let [density, v] = self.expanded(pressure);
            let c = self.sound([density, pressure]);
            ((v - c) / (1.0 - v * c), density, v)
        };
        let (end, density, v) = back(between);
        if place > end {
            return make(density, between, v);
        }
        if place < -self.sound(self.left) {
            return make(self.left[0], self.left[1], 0.0);
        }
        let (mut low, mut high) = (between, self.left[1]);
        for _ in 0..200 {
            let middle = 0.5 * (low + high);
            if back(middle).0 > place {
                low = middle;
            } else {
                high = middle;
            }
        }
        let pressure = 0.5 * (low + high);
        let (_, density, v) = back(pressure);
        make(density, pressure, v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The numbers that Stone et al. (2008) test their program with.
    #[test]
    fn ripples_go_as_fast_as_they_should() {
        let gas = State {
            density: 1.0,
            pressure: 0.6,
            speed: [0.0; 3],
            field: [1.0, libm::sqrt(2.0), 0.5],
        };
        for (kind, speed) in [
            (Ripple::Fast, 2.0),
            (Ripple::Turning, 1.0),
            (Ripple::Slow, 0.5),
            (Ripple::Entropy, 0.0),
        ] {
            assert!((ripple(kind, &gas, 5.0 / 3.0).0 - speed).abs() < 1e-14);
        }
    }

    #[test]
    fn a_disk_grows_fastest_with_three_quarters_of_its_spin() {
        let best = libm::sqrt(15.0) / 4.0;
        assert!((disk_growth(1.0, 1.5, 1.0, best) - 0.75).abs() < 1e-14);
        assert!(disk_growth(1.0, 1.5, 1.0, libm::sqrt(3.0) * 0.99) > 0.0);
        assert!(disk_growth(1.0, 1.5, 1.0, libm::sqrt(3.0) * 1.01) == 0.0);
    }

    /// The field in the middle of the ring, where it points along the axis, by hand, and the
    /// largest pressures anywhere.
    #[test]
    fn loops_are_as_strong_as_asked() {
        let strong = Torus {
            inner: 20.0,
            densest: 41.0,
            heat_ratio: 13.0 / 9.0,
            ..Torus::COMPARED
        };
        for (ring, spread) in [(Torus::COMPARED, Spread::Weak), (strong, Spread::Strong)] {
            let loops = Loops::new(ring, spread, 100.0);
            let mut most = [0.0_f64; 2];
            for i in 0..300 {
                let r = ring.inner * (1.0 + 0.02 * f64::from(i));
                for j in -30..=30 {
                    let theta = 0.5 * PI + 0.03 * f64::from(j);
                    let Some(gas) = ring.at(r, theta) else {
                        continue;
                    };
                    let square = loops.square(r, theta, &gas);
                    most[0] = most[0].max(gas.pressure);
                    most[1] = most[1].max(0.5 * square);
                    if j == 0 {
                        let there = |r: f64| loops.at([r, theta, 0.0])[2];
                        let grow = (there(r + 1e-3) - there(r - 1e-3)) / 2e-3;
                        // The volume of space is larger by this much than r² in flat space.
                        let field = grow / r / libm::sqrt(1.0 + 2.0 / r);
                        let space = Space::<f64>::new(ring.spin, r, 1.0, 0.0);
                        let turn = space.local(0, gas.speed);
                        let wanted = field * field / (1.0 + dot(turn, turn));
                        assert!((square - wanted).abs() < 1e-3 * wanted + 1e-12);
                    }
                }
            }
            let beta = most[0] / most[1];
            println!("{spread:?}: {beta}");
            assert!((97.0..106.0).contains(&beta), "{beta}");
        }
    }

    #[test]
    fn noise_is_even() {
        let (mut sum, mut square) = (0.0, 0.0);
        for n in 0..10_000 {
            let value = noise([1.0 + 0.1 * f64::from(n), 0.5, 0.0], 1);
            sum += value / 1e4;
            square += value * value / 1e4;
        }
        println!("{sum} {square}");
        assert!(sum.abs() < 0.01 && (12.0 * square - 1.0).abs() < 0.03);
        assert_ne!(noise([1.0; 3], 1), noise([1.0; 3], 2));
    }

    /// Mass, momentum and energy have to go through the shock and the middle.
    #[test]
    fn a_fast_tube_keeps_everything() {
        let tube = FastTube {
            left: [1.0, 1000.0],
            right: [0.1, 1.0],
            heat_ratio: 4.0 / 3.0,
        };
        // All that there is between two places after a time of 1, against what was there before and
        // the pressure at both ends.
        let count = 20_000;
        let step = 2.4 / f64::from(count);
        let mut sum = [0.0; 3];
        for n in 0..count {
            let q = tube.at(-1.2 + (f64::from(n) + 0.5) * step);
            let u = q.speed[0];
            let gamma = libm::sqrt(1.0 + u * u);
            let heavy = q.density + 4.0 * q.pressure;
            sum[0] += q.density * gamma * step;
            sum[1] += heavy * gamma * u * step;
            sum[2] += (heavy * gamma * gamma - q.pressure) * step;
        }
        let wanted = [1.2 * 1.1, 999.0, 1.2 * (1.0 + 3000.0 + 0.1 + 3.0)];
        for (found, wanted) in sum.into_iter().zip(wanted) {
            assert!((found / wanted - 1.0).abs() < 3e-4, "{found} {wanted}");
        }
    }
}
