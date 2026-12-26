//! Paths of light around a spinning black hole, as a point that moves on a ball.
//!
//! Light around a black hole keeps its energy `E`, its spin around the axis `L`, and Carter's
//! constant. In Mino time `s`, where the path goes `dx/dλ = (dx/ds) / Σ`, the radius and the
//! direction then move without knowing of each other. With `v = 1/r`, and the direction as a point
//! `n` on a ball of radius one, both follow from polynomials:
//!
//! ```text
//! v'' = (a²E² - C) v + 3K v² - 2a²(C - L²) v³
//! n'' = a²E² z ẑ - (C + 2a²E² z²) n              with z = n·ẑ
//! ```
//!
//! `C` is Carter's constant plus `L²`, and `K = C - 2aEL + a²E²`. Nothing in them becomes infinite:
//! not at the horizon, not on the axis, and not at infinity, where `v = 0`. So a method for
//! `y'' = f(y)` by Nyström takes few steps, `f32` is enough, and the direction of the sky that a
//! path ends in is exact. The momentum of the light follows from the constants everywhere.
//!
//! Places are in coordinates of Kerr and Schild that fall in with light, so they are fine at the
//! horizon that things fall through. Units are G = c = M = 1.

use glam::{DMat4, DVec3, DVec4};

/// Space around a black hole that spins around the z axis.
///
/// Vectors in it have four parts: time, radius, and the way south and east on the ball of
/// directions (`dθ` and `sin θ dφ`), so nothing goes wrong on the axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Kerr {
    /// Angular momentum over the square of the mass, between -1 and 1.
    pub spin: f64,
}

/// A place around a black hole, and a time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Place {
    /// Time of Kerr and Schild, in coordinates that fall in with light.
    pub time: f64,
    /// Radius of Boyer and Lindquist.
    pub radius: f64,
    /// Where it is on the ball of directions: `(sin θ cos φ, sin θ sin φ, cos θ)`.
    pub direction: DVec3,
}

impl Place {
    /// From the angle to the axis and the angle around it.
    pub fn new(time: f64, radius: f64, theta: f64, phi: f64) -> Self {
        let ((sin, cos), (east, ahead)) = (libm::sincos(theta), libm::sincos(phi));
        Self {
            time,
            radius,
            direction: DVec3::new(sin * ahead, sin * east, cos),
        }
    }

    /// The angle around the axis.
    pub fn phi(&self) -> f64 {
        libm::atan2(self.direction.y, self.direction.x)
    }

    /// Distance from the axis on the ball of directions, `sin θ`.
    pub fn width(&self) -> f64 {
        libm::hypot(self.direction.x, self.direction.y)
    }
}

/// The ways south and east on the ball of directions. On the axis, any two will do.
pub fn compass(direction: DVec3) -> (DVec3, DVec3) {
    let width = libm::hypot(direction.x, direction.y);
    let east = if width > 1e-12 {
        DVec3::new(-direction.y / width, direction.x / width, 0.0)
    } else {
        DVec3::Y
    };
    (east.cross(direction), east)
}

impl Kerr {
    /// The horizon that nothing comes back from.
    pub fn horizon(self) -> f64 {
        1.0 + self.root()
    }

    /// The horizon inside of it, where predictions end.
    pub fn inner_horizon(self) -> f64 {
        1.0 - self.root()
    }

    /// Half the distance between the horizons.
    fn root(self) -> f64 {
        libm::sqrt((1.0 - self.spin * self.spin).max(0.0))
    }

    /// `r² - 2r + a²`, which is zero at both horizons.
    pub fn delta(self, radius: f64) -> f64 {
        (radius - self.horizon()) * (radius - self.inner_horizon())
    }

    /// `r² + a² cos² θ`.
    pub fn sigma(self, radius: f64, z: f64) -> f64 {
        radius * radius + self.spin * self.spin * z * z
    }

    /// The metric, for vectors with their index up.
    pub fn metric(self, radius: f64, z: f64) -> DMat4 {
        let a = self.spin;
        let sigma = self.sigma(radius, z);
        let pull = 2.0 * radius / sigma;
        let wide = libm::sqrt((1.0 - z * z).max(0.0));
        let turn = a * wide;
        DMat4::from_cols(
            DVec4::new(pull - 1.0, pull, 0.0, -turn * pull),
            DVec4::new(pull, 1.0 + pull, 0.0, -turn * (1.0 + pull)),
            DVec4::new(0.0, 0.0, sigma, 0.0),
            DVec4::new(
                -turn * pull,
                -turn * (1.0 + pull),
                0.0,
                sigma + turn * turn * (1.0 + pull),
            ),
        )
    }

    /// The inverse of the metric, for vectors with their index down.
    pub fn inverse_metric(self, radius: f64, z: f64) -> DMat4 {
        let sigma = self.sigma(radius, z);
        let pull = 2.0 * radius / sigma;
        // sin θ dφ is what a vector has, so this has 1 / Σ where the usual form has 1 / (Σ sin² θ).
        let turn = self.spin * libm::sqrt((1.0 - z * z).max(0.0)) / sigma;
        DMat4::from_cols(
            DVec4::new(-1.0 - pull, pull, 0.0, 0.0),
            DVec4::new(pull, self.delta(radius) / sigma, 0.0, turn),
            DVec4::new(0.0, 0.0, 1.0 / sigma, 0.0),
            DVec4::new(0.0, turn, 0.0, 1.0 / sigma),
        )
    }

    /// What to add to the time of Boyer and Lindquist to get that of Kerr and Schild, `∫ 2r/Δ dr`,
    /// and the same for the angle around the axis, `∫ a/Δ dr`.
    pub fn twist(self, radius: f64) -> (f64, f64) {
        let (outer, inner) = (self.horizon(), self.inner_horizon());
        let gap = outer - inner;
        let far = libm::log((radius - outer).abs().max(1e-300));
        let near = libm::log((radius - inner).abs().max(1e-300));
        (
            2.0 * (outer * far - if inner > 0.0 { inner * near } else { 0.0 }) / gap,
            self.spin * (far - near) / gap,
        )
    }

    /// How far light with this energy and spin gets into the frame of the hole: `E(r²+a²) - aL`,
    /// divided by `r²`.
    fn lead(self, energy: f64, spin: f64, v: f64) -> f64 {
        let a = self.spin;
        energy + a * (a * energy - spin) * v * v
    }
}

/// A path of light, followed backwards from the eye.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    pub kerr: Kerr,
    /// `E`, against the frequency that the eye sees. Far away it is 1.
    pub energy: f64,
    /// `L`.
    pub spin: f64,
    /// Carter's constant plus `L²`.
    pub total: f64,
    /// `1/r`.
    pub v: f64,
    /// Where on the ball of directions it is, but for the turn in `around`.
    pub n: DVec3,
    /// How fast both change along the way back.
    pub v_rate: f64,
    pub n_rate: DVec3,
    /// If the light goes outwards here. It decides what the next two are measured in.
    pub outwards: bool,
    /// Time without the part that becomes infinite: `t - r*` for light that goes outwards, and
    /// `t + r*` for light that goes in, where `dr*/dr = (r²+a²)/Δ`.
    pub time: f64,
    /// Turn around the axis that belongs to the hole, in coordinates that go along with the light.
    pub around: f64,
}

impl Ray {
    /// The light that reaches an eye. `momentum` has its index down (time, radius, south, east),
    /// and points the way in which the light goes.
    pub fn arriving(kerr: Kerr, place: &Place, momentum: DVec4) -> Self {
        let (r, z) = (place.radius, place.direction.z);
        let raised = kerr.inverse_metric(r, z) * momentum;
        let (south, east) = compass(place.direction);
        let v = 1.0 / r;
        let rate = south * momentum.z + east * momentum.w;
        let energy = -momentum.x;
        let a = kerr.spin;
        let outward = kerr.sigma(r, z) * raised.y;
        let mut ray = Self {
            kerr,
            energy,
            spin: momentum.w * place.width(),
            total: rate.length_squared() - (a * energy * z) * (a * energy * z),
            v,
            n: place.direction,
            v_rate: outward * v * v,
            n_rate: -rate,
            // Inside the horizon only coordinates that fall in are any good.
            outwards: outward > 0.0 && r > kerr.horizon(),
            time: place.time + r,
            around: 0.0,
        };
        if ray.outwards {
            let (time, turn) = kerr.twist(r);
            ray.time -= 2.0 * (r + time);
            ray.around -= 2.0 * turn;
        }
        ray
    }

    /// The light that arrives at a place far away, in the direction `eye`, at the time `time` of
    /// `t - r*` there. `offset` says where on the picture: it is at right angles to `eye`, and its
    /// length is how far the light would pass the hole if it weren't bent.
    pub fn from_afar(kerr: Kerr, eye: DVec3, offset: DVec3, time: f64) -> Self {
        let a = kerr.spin;
        let (_, east) = compass(eye);
        let width = libm::hypot(eye.x, eye.y);
        Self {
            kerr,
            energy: 1.0,
            spin: -offset.dot(east) * width,
            total: offset.length_squared() - a * a * eye.z * eye.z,
            v: 0.0,
            n: eye,
            v_rate: 1.0,
            n_rate: offset,
            outwards: true,
            time,
            around: 0.0,
        }
    }

    /// `K`, which is zero for light that goes straight in or out.
    pub fn k(&self) -> f64 {
        let swing = self.kerr.spin * self.energy;
        self.total + swing * (swing - 2.0 * self.spin)
    }

    fn v_pull(&self, v: f64) -> f64 {
        let a = self.kerr.spin;
        let swing = a * self.energy;
        v * (swing * swing - self.total
            + v * (3.0 * self.k() - v * 2.0 * a * a * (self.total - self.spin * self.spin)))
    }

    fn n_pull(&self, n: DVec3) -> DVec3 {
        let swing = self.kerr.spin * self.energy;
        let pull = swing * swing * n.z;
        DVec3::Z * pull - n * (self.total + 2.0 * pull * n.z)
    }

    /// How fast `time` and `around` change along the way back.
    fn sums(&self, v: f64, v_rate: f64, z: f64) -> (f64, f64) {
        let a = self.kerr.spin;
        let lead = self.kerr.lead(self.energy, self.spin, v);
        let along = if self.outwards { v_rate } else { -v_rate };
        let share = self.k() / (lead + along);
        (
            -((1.0 + a * a * v * v) * share + a * (self.spin - a * self.energy * (1.0 - z * z))),
            -a * (share * v * v - self.energy),
        )
    }

    /// Go back by `step` in Mino time, with the method of Nyström of order four.
    pub fn step(&mut self, step: f64) {
        let half = 0.5 * step;
        let (v, w, n, m) = (self.v, self.v_rate, self.n, self.n_rate);
        let (v1, n1) = (self.v_pull(v), self.n_pull(n));
        let (v_mid, n_mid) = (
            v + half * (w + 0.5 * half * v1),
            n + (m + n1 * (0.5 * half)) * half,
        );
        let (v2, n2) = (self.v_pull(v_mid), self.n_pull(n_mid));
        let (v_end, n_end) = (v + step * (w + half * v2), n + (m + n2 * half) * step);
        let (v3, n3) = (self.v_pull(v_end), self.n_pull(n_end));
        let sixth = step / 6.0;
        self.v = v + step * (w + sixth * (v1 + 2.0 * v2));
        self.n = n + (m + (n1 + n2 * 2.0) * sixth) * step;
        self.v_rate = w + sixth * (v1 + 4.0 * v2 + v3);
        self.n_rate = m + (n1 + n2 * 4.0 + n3) * sixth;

        let start = self.sums(v, w, n.z);
        let middle = self.sums(v_mid, w + half * 0.5 * (v1 + v2), n_mid.z);
        let end = self.sums(self.v, self.v_rate, self.n.z);
        self.time += sixth * (start.0 + 4.0 * middle.0 + end.0);
        self.around += sixth * (start.1 + 4.0 * middle.1 + end.1);
        self.turn_around();
    }

    /// Change what the sums are measured in where the light turns from going in to going out.
    fn turn_around(&mut self) {
        let outwards = self.v_rate > 0.0;
        let radius = 1.0 / self.v;
        if outwards == self.outwards || radius <= self.kerr.horizon() || self.v <= 0.0 {
            return;
        }
        let (time, turn) = self.kerr.twist(radius);
        let sign = if outwards { -2.0 } else { 2.0 };
        self.time += sign * (radius + time);
        self.around += sign * turn;
        self.outwards = outwards;
    }

    pub fn radius(&self) -> f64 {
        1.0 / self.v
    }

    /// If no light can come this way from outside: the path back ends at the horizon, where all
    /// clocks stop.
    pub fn is_dark(&self) -> bool {
        let v = 1.0 / self.kerr.horizon();
        let lead = |v: f64| self.kerr.lead(self.energy, self.spin, v);
        if self.v < v {
            // Light can't be there. So a step went through a wall that is thinner than itself.
            return lead(self.v) <= 0.0;
        }
        // Inside, light from outside still has its way in, always inwards. The rest clung to the
        // horizon.
        self.v_rate > 0.0 || lead(v) <= 0.0
    }

    /// Where the light is, and when.
    pub fn place(&self) -> Place {
        let radius = self.radius();
        let (mut time, mut turn) = (self.time - radius, self.around);
        if self.outwards {
            let more = self.kerr.twist(radius);
            time += 2.0 * (radius + more.0);
            turn += 2.0 * more.1;
        }
        Place {
            time,
            radius,
            direction: turned(self.n, turn),
        }
    }

    /// The direction of the sky that the light came from, once `v` is zero.
    pub fn sky(&self) -> DVec3 {
        turned(self.n, self.around).normalize()
    }

    /// The momentum with its index down, the way the light goes: time, radius, south, east.
    pub fn momentum(&self) -> DVec4 {
        let (south, east) = compass(self.n);
        DVec4::new(
            -self.energy,
            self.inflow() - self.energy,
            -self.n_rate.dot(south),
            -self.n_rate.dot(east),
        )
    }

    /// `(E(r²+a²) - aL + r') / Δ`, without the loss of digits that this has for light that goes in.
    fn inflow(&self) -> f64 {
        let lead = self.kerr.lead(self.energy, self.spin, self.v);
        if self.v_rate > 0.0 {
            let v = self.v;
            let a = self.kerr.spin;
            (lead + self.v_rate) / (1.0 - 2.0 * v + a * a * v * v)
        } else {
            self.k() * self.v * self.v / (lead - self.v_rate)
        }
    }

    /// The momentum with its index up.
    pub fn raised(&self) -> DVec4 {
        self.kerr.inverse_metric(self.radius(), self.n.z) * self.momentum()
    }

    /// How far `v'² = V(v)` and `n'² = C + a²E² z²` are from true, against the larger part.
    pub fn drift(&self) -> f64 {
        let a = self.kerr.spin;
        let (v, swing) = (self.v, a * self.energy);
        let carter = self.total - self.spin * self.spin;
        let wanted = self.energy * self.energy
            + v * v * (swing * swing - self.total + v * (2.0 * self.k() - v * a * a * carter));
        let radial = (self.v_rate * self.v_rate - wanted).abs() / (self.energy * self.energy);
        let length = self.total + swing * swing * self.n.z * self.n.z;
        let polar = (self.n_rate.length_squared() - length).abs() / length.max(1e-300);
        radial.max(polar)
    }

    /// The step that turns the path by about `angle`.
    pub fn stride(&self, angle: f64) -> f64 {
        let swing = self.kerr.spin * self.energy;
        let pull = self.total.abs() + swing * swing + 6.0 * self.k().abs() * self.v;
        angle / libm::sqrt(pull + self.energy * self.energy)
    }

    /// The step that ends at `v = 0`, if one of `step` would go past it.
    pub fn to_the_end(&self, step: f64) -> Option<f64> {
        let pull = self.v_pull(self.v);
        let after = self.v + step * (self.v_rate + 0.5 * step * pull);
        if self.v_rate >= 0.0 || after > 0.0 {
            return None;
        }
        // Newton's method on where the step itself would end.
        let mut found = -self.v / self.v_rate;
        for _ in 0..4 {
            let mut trial = *self;
            trial.step(found);
            found -= trial.v / trial.v_rate;
        }
        Some(found)
    }

    /// The direction of the sky that the light came from, or `None` if it came from the hole. Each
    /// step turns the path by about `angle`: 0.05 is enough for a millionth of a radian.
    pub fn origin(mut self, angle: f64) -> Option<DVec3> {
        while !self.is_dark() {
            let step = self.stride(angle);
            if let Some(last) = self.to_the_end(step) {
                self.step(last);
                return Some(self.sky());
            }
            self.step(step);
        }
        None
    }

    /// The constant of Walker and Penrose of the light for a direction of polarisation `f` (index
    /// up): it doesn't change when `f` is carried along the path. Real and imaginary part.
    pub fn carried(&self, f: DVec4) -> [f64; 2] {
        let a = self.kerr.spin;
        let (r, z) = (self.radius(), self.n.z);
        let sin = libm::sqrt((1.0 - z * z).max(1e-300));
        let sigma = self.kerr.sigma(r, z);
        let turn = a * sin;
        let lead = self.kerr.lead(self.energy, self.spin, self.v) * r * r;
        let (south, _) = compass(self.n);
        let k_radius = self.v_rate * r * r / sigma;
        let k_south = -self.n_rate.dot(south) / sigma;
        let k_time = (lead + (2.0 * r - turn * turn) * self.inflow()) / sigma;
        let k_east = (self.spin - a * self.energy * sin * sin) / sin;
        let along = k_time * f.y - k_radius * (f.x - turn * f.w);
        let across = k_east * f.z - k_south * ((r * r + a * a) * f.w - turn * (f.x + f.y));
        product([r, -a * z], [along, -across])
    }

    /// The same constant far away, where [`Ray::from_afar`] starts, for a direction of polarisation
    /// on the picture.
    pub fn carried_from_afar(&self, on_picture: DVec3) -> [f64; 2] {
        let a = self.kerr.spin;
        let sin = libm::hypot(self.n.x, self.n.y).max(1e-300);
        let (south, east) = compass(self.n);
        let (south, east) = (on_picture.dot(south), on_picture.dot(east));
        let along = a * sin * east + on_picture.dot(self.n_rate);
        let across = (self.spin - a * self.energy * sin * sin) / sin * south
            + self.n_rate.dot(compass(self.n).0) * east;
        [along, -across]
    }
}

/// Product of two complex numbers.
pub fn product(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

fn turned(n: DVec3, angle: f64) -> DVec3 {
    let (sin, cos) = libm::sincos(angle);
    DVec3::new(cos * n.x - sin * n.y, sin * n.x + cos * n.y, n.z)
}
