//! Random numbers in `f64`, and directions.

use ferron_core::Rng;

pub type Vec3 = [f64; 3];

pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `a + s b`
pub fn along(a: Vec3, b: Vec3, s: f64) -> Vec3 {
    std::array::from_fn(|i| a[i] + s * b[i])
}

pub fn length(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}

pub fn unit(a: Vec3) -> Vec3 {
    let length = length(a);
    a.map(|v| v / length)
}

/// Random numbers for one history.
#[derive(Clone, Debug)]
pub struct Dice(Rng);

impl Dice {
    pub fn new(seed: u64, stream: u64) -> Self {
        Self(Rng::new(seed, stream))
    }

    /// A number between 0 and 1, but neither of them.
    pub fn roll(&mut self) -> f64 {
        (f64::from(self.0.next_u32()) + 0.5) / 4_294_967_296.0
    }

    /// How far it is to something that happens once in a length of 1, on average.
    pub fn far(&mut self) -> f64 {
        -libm::log(self.roll())
    }

    /// A number from the normal distribution (Box and Muller).
    pub fn normal(&mut self) -> f64 {
        let size = (2.0 * self.far()).sqrt();
        size * libm::cos(std::f64::consts::TAU * self.roll())
    }

    /// How many things happen if it is `mean` on average.
    pub fn count(&mut self, mean: f64) -> u32 {
        if mean > 400.0 {
            return (mean + mean.sqrt() * self.normal() + 0.5).max(0.0) as u32;
        }
        // Knuth's way, in pieces that don't become too small for a float.
        let (mut left, mut count) = (mean, 0);
        loop {
            left -= self.far();
            if left < 0.0 {
                return count;
            }
            count += 1;
        }
    }

    /// Any direction, or any in the plane.
    pub fn direction(&mut self, flat: bool) -> Vec3 {
        let (sin, cos) = libm::sincos(std::f64::consts::TAU * self.roll());
        if flat {
            return [cos, sin, 0.0];
        }
        let z = 2.0 * self.roll() - 1.0;
        let r = (1.0 - z * z).max(0.0).sqrt();
        [r * cos, r * sin, z]
    }

    /// Turn a direction by an angle whose cosine is given, to any side. In a plane there are two.
    pub fn turned(&mut self, from: Vec3, cos: f64, flat: bool) -> Vec3 {
        let around = std::f64::consts::TAU * self.roll();
        turn(from, cos, around, flat)
    }
}

/// Turn a direction by an angle whose cosine is given, to the side that `around` says.
pub fn turn(from: Vec3, cos: f64, around: f64, flat: bool) -> Vec3 {
    let cos = cos.clamp(-1.0, 1.0);
    let sin = (1.0 - cos * cos).sqrt();
    if flat {
        let side = if around < std::f64::consts::PI {
            sin
        } else {
            -sin
        };
        return unit([
            from[0] * cos - from[1] * side,
            from[1] * cos + from[0] * side,
            0.0,
        ]);
    }
    let (a, b) = sides(from);
    let (up, right) = libm::sincos(around);
    unit(std::array::from_fn(|i| {
        from[i] * cos + (a[i] * right + b[i] * up) * sin
    }))
}

/// Two directions that are square to one and to each other.
pub fn sides(from: Vec3) -> (Vec3, Vec3) {
    let other = if from[0].abs() < 0.6 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let a = unit(cross(from, other));
    (a, cross(from, a))
}
