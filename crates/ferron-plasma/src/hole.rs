//! Space around a rotating black hole, in the coordinates of Kerr and Schild that fall in with
//! light, for a mass of 1: the reference for `space_hole.wgsl`.
//!
//! Vectors are kept in **even parts**: along the radius, along `θ` times `r`, and along `φ` times
//! `r sin θ`. Those stay finite on the axis and are about as large as they look, everywhere.

use crate::physics::State;
use crate::real::Real;

/// What space is like at a place. All parts are even ones.
#[derive(Clone, Copy, Debug)]
pub struct Space<R> {
    /// Radius, and sine and cosine of `θ`.
    pub radius: R,
    pub sin: R,
    pub cos: R,
    /// How fast the clock of somebody goes who falls in along the normal of the time slices, and how
    /// fast the coordinates move past them along the radius.
    pub lapse: R,
    /// The first of these without 1.
    pub lag: R,
    pub shift: R,
    /// From a vector to its parts along three directions at right angles: along the normal of a ball
    /// of constant radius, along `φ`, how much of the radius goes along `φ`, and along `θ`.
    pub normal: R,
    pub around: R,
    pub lean: R,
    pub south: R,
    /// The same for a plane of constant `φ`: along its normal, along the radius, and how much of `φ`
    /// goes along the radius.
    pub normal2: R,
    pub outward: R,
    pub lean2: R,
    /// Volume of space, and of space and time, by `sin θ`.
    pub volume: R,
    pub spacetime: R,
}

impl<R: Real> Space<R> {
    pub fn new(spin: R, radius: R, sin: R, cos: R) -> Self {
        let one = R::of(1.0);
        let a2 = spin * spin;
        let r2 = radius * radius;
        let sigma = r2 + a2 * cos * cos;
        let pull = R::of(2.0) * radius / sigma;
        let more = one + pull;
        let root = more.sqrt();
        let lapse = one / root;
        // The metric, as lower parts of even vectors.
        let rr = more;
        let rp = -spin * sin * more / radius;
        let tt = sigma / r2;
        let pp = (r2 + a2 + pull * a2 * sin * sin) / r2;
        // And two upper ones.
        let up_rr = pp * r2 / (more * sigma);
        let up_pp = r2 / sigma;
        Self {
            radius,
            sin,
            cos,
            lapse,
            lag: -pull / (root * (one + root)),
            shift: pull / more,
            normal: one / up_rr.sqrt(),
            around: pp.sqrt(),
            lean: rp / pp.sqrt(),
            south: tt.sqrt(),
            normal2: one / up_pp.sqrt(),
            outward: rr.sqrt(),
            lean2: rp / rr.sqrt(),
            volume: sigma * root,
            spacetime: sigma,
        }
    }

    /// Flat space, with even cells.
    pub fn flat() -> Self {
        let (zero, one) = (R::of(0.0), R::of(1.0));
        Self {
            radius: one,
            sin: one,
            cos: zero,
            lapse: one,
            lag: zero,
            shift: zero,
            normal: one,
            around: one,
            lean: zero,
            south: one,
            normal2: one,
            outward: one,
            lean2: zero,
            volume: one,
            spacetime: one,
        }
    }

    /// Parts of a vector at right angles, with that across a face along `axis` first and the other
    /// two after it in turn.
    pub fn local(&self, axis: usize, v: [R; 3]) -> [R; 3] {
        let across = v[1] * self.south;
        if axis == 2 {
            return [
                v[2] * self.normal2,
                v[0] * self.outward + v[2] * self.lean2,
                across,
            ];
        }
        let radial = v[0] * self.normal;
        let around = v[2] * self.around + v[0] * self.lean;
        if axis == 0 {
            [radial, across, around]
        } else {
            [across, around, radial]
        }
    }

    /// Back to even parts, for `axis` 0.
    pub fn even(&self, v: [R; 3]) -> [R; 3] {
        let radial = v[0] / self.normal;
        [
            radial,
            v[1] / self.south,
            (v[2] - radial * self.lean) / self.around,
        ]
    }

    /// Lower parts of a momentum from those of [`Space::local`].
    pub fn lower(&self, axis: usize, m: [R; 3]) -> [R; 3] {
        if axis == 2 {
            let [around, radial, south] = m;
            return [
                radial * self.outward,
                south * self.south,
                around * self.normal2 + radial * self.lean2,
            ];
        }
        let [radial, south, around] = if axis == 0 { m } else { [m[2], m[0], m[1]] };
        [
            radial * self.normal + around * self.lean,
            south * self.south,
            around * self.around,
        ]
    }

    /// The other way, for `axis` 0.
    pub fn raise(&self, m: [R; 3]) -> [R; 3] {
        let around = m[2] / self.around;
        [
            (m[0] - around * self.lean) / self.normal,
            m[1] / self.south,
            around,
        ]
    }

    /// A state with vectors at right angles.
    pub fn stand(&self, axis: usize, q: &State<R>) -> State<R> {
        State {
            speed: self.local(axis, q.speed),
            field: self.local(axis, q.field),
            ..*q
        }
    }

    /// How the metric changes along the radius and along `θ`: for each, by how much the lapse and
    /// the shift grow, and `rr`, `rφ`, `θθ` and `φφ`.
    pub fn slopes(&self, spin: R) -> [[R; 6]; 2] {
        let (one, two) = (R::of(1.0), R::of(2.0));
        let (r, s, c) = (self.radius, self.sin, self.cos);
        let a2 = spin * spin;
        let r2 = r * r;
        let sigma = self.spacetime;
        let pull = two * r / sigma;
        let more = one + pull;
        let along_r = two * (a2 * c * c - r2) / (sigma * sigma);
        let along_t = R::of(4.0) * a2 * r * c * s / (sigma * sigma);
        let cube = self.lapse * self.lapse * self.lapse;
        let half = R::of(0.5);
        [
            [
                -half * cube * along_r,
                cube * self.lapse * along_r,
                along_r,
                -spin * s * along_r / r,
                two / r,
                (two * r + a2 * s * s * along_r) / r2,
            ],
            [
                -half * cube * along_t,
                cube * self.lapse * along_t,
                along_t,
                -spin * (two * c * more + s * along_t) / r,
                -two * a2 * c * s / r2,
                (two * c / s * (r2 + a2 + pull * a2 * s * s)
                    + two * pull * a2 * s * c
                    + a2 * s * s * along_t)
                    / r2,
            ],
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The metric in even parts, as the definition has it.
    fn metric(spin: f64, r: f64, theta: f64) -> [[f64; 3]; 3] {
        let (s, c) = (libm::sin(theta), libm::cos(theta));
        let sigma = r * r + spin * spin * c * c;
        let f = 2.0 * r / sigma;
        let rp = -spin * s * s * (1.0 + f);
        let pp = s * s * (r * r + spin * spin + f * spin * spin * s * s);
        [[1.0 + f, 0.0, rp], [0.0, sigma, 0.0], [rp, 0.0, pp]]
    }

    #[test]
    fn parts_at_right_angles_have_the_right_length() {
        for (spin, r, theta) in [(0.0, 3.0, 1.0), (0.9, 1.3, 0.2), (0.97, 6.0, 2.4)] {
            let (s, c) = (libm::sin(theta), libm::cos(theta));
            let space = Space::new(spin, r, s, c);
            let scale = [1.0, r, r * s];
            let g = metric(spin, r, theta);
            let v = [0.3, -0.5, 0.7];
            let w = [0.9, 0.1, -0.2];
            let mut wanted = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    wanted += g[i][j] * v[i] * w[j] / (scale[i] * scale[j]);
                }
            }
            for axis in 0..3 {
                let (x, y) = (space.local(axis, v), space.local(axis, w));
                let found = crate::physics::dot(x, y);
                assert!((found - wanted).abs() < 1e-13, "{axis}: {found} {wanted}");
                let low = space.lower(axis, x);
                let found = crate::physics::dot(low, w);
                assert!((found - wanted).abs() < 1e-13, "{axis}: {found} {wanted}");
            }
            let back = space.even(space.local(0, v));
            let up = space.raise(space.lower(0, w));
            for k in 0..3 {
                assert!((back[k] - v[k]).abs() < 1e-13);
                assert!((up[k] - w[k]).abs() < 1e-13);
            }
            let det = g[1][1] * (g[0][0] * g[2][2] - g[0][2] * g[0][2]);
            assert!((space.volume * s - libm::sqrt(det)).abs() < 1e-12);
            assert!((space.spacetime * s - space.lapse * libm::sqrt(det)).abs() < 1e-12);
        }
    }

    #[test]
    fn slopes_are_those_of_the_metric() {
        let (spin, r, theta) = (0.9, 2.0, 0.8);
        let at = |r: f64, theta: f64| {
            let space = Space::new(spin, r, libm::sin(theta), libm::cos(theta));
            let g = metric(spin, r, theta);
            [space.lapse, space.shift, g[0][0], g[0][2], g[1][1], g[2][2]]
        };
        let h = 1e-5;
        let found = Space::new(spin, r, libm::sin(theta), libm::cos(theta)).slopes(spin);
        let rs = r * libm::sin(theta);
        let scale = [1.0, 1.0, 1.0, rs, r * r, rs * rs];
        for (axis, step) in [(0, [h, 0.0]), (1, [0.0, h])] {
            let up = at(r + step[0], theta + step[1]);
            let down = at(r - step[0], theta - step[1]);
            for k in 0..6 {
                let wanted = (up[k] - down[k]) / (2.0 * h) / scale[k];
                let found = found[axis][k];
                assert!(
                    (found - wanted).abs() < 1e-8,
                    "{axis} {k}: {found} {wanted}"
                );
            }
        }
    }
}
