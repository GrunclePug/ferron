//! How much a particle counts for what is around it.

use std::f64::consts::PI;

use ferron_core::Dim;

/// How far a particle reaches, in distances between particles.
pub const REACH: f32 = 2.0;

/// What the weight of a particle has to be multiplied with, so that all weights around a point add
/// up to 1. For a reach of 1.
pub fn norm<D: Dim>() -> f64 {
    if D::AXES == 2 {
        40.0 / (7.0 * PI)
    } else {
        8.0 / PI
    }
}

/// The cubic spline, for a distance as a fraction of the reach, without [`norm`].
pub fn weight(q: f64) -> f64 {
    if q < 0.5 {
        6.0 * q * q * (q - 1.0) + 1.0
    } else if q < 1.0 {
        let rest = 1.0 - q;
        2.0 * rest * rest * rest
    } else {
        0.0
    }
}

/// The weights of a straight line or a flat sheet of particles, `away` from one of them. For a
/// distance between particles of 1 and a reach of [`REACH`].
pub fn sheet<D: Dim>(away: f64) -> f64 {
    let reach = f64::from(REACH);
    let steps = libm::ceil(reach) as i32;
    let across = if D::AXES == 2 { 0 } else { steps };
    let mut sum = 0.0;
    for x in -steps..=steps {
        for z in -across..=across {
            let along = libm::hypot(f64::from(x), f64::from(z));
            sum += weight(libm::hypot(along, away) / reach);
        }
    }
    sum * norm::<D>() / libm::pow(reach, D::AXES as f64)
}

/// Calls `visit` with the distance of each neighbour in a square or cubic pattern with a spacing of
/// 1.
fn pattern<D: Dim>(mut visit: impl FnMut(f64)) {
    let steps = REACH as i32;
    let deep = if D::AXES == 2 { 0 } else { steps };
    for x in -steps..=steps {
        for y in -steps..=steps {
            for z in -deep..=deep {
                let squared = x * x + y * y + z * z;
                if squared > 0 && f64::from(squared) < f64::from(REACH * REACH) {
                    visit(libm::sqrt(f64::from(squared)));
                }
            }
        }
    }
}

/// The part of the viscous force that depends on the distance. With the slope of the cubic spline,
/// as usual, a cubic pattern is twice as thick along its diagonals as along its sides. With this it
/// is the same in all directions within a few percent.
fn drag(r: f64) -> f64 {
    let q = r / f64::from(REACH);
    (1.0 - q * q) / (r * (r * r + SOFTENING))
}

/// Keeps the viscous force finite for particles in the same place. In spacings squared.
pub const SOFTENING: f64 = 0.04;

/// The factor that the viscous force needs, for a spacing of 1: two pieces with the volumes
/// `a` and `b` that are `x` apart and move at `v` push each other with
/// `a * b * factor * viscosity * drag * dot(v, x) * x`.
///
/// It is chosen for a pattern of particles in which the speed across one direction grows with the
/// square of the way along another. The mean over all directions of what `drag` is multiplied with
/// is then `r^4 / (axes (axes + 2))`.
pub fn friction<D: Dim>() -> f64 {
    let axes = D::AXES as f64;
    let mut sum = 0.0;
    pattern::<D>(|r| sum += r * r * r * r * drag(r));
    2.0 * axes * (axes + 2.0) / sum
}

/// How much a particle counts for surface tension, for a distance as a fraction of the reach. It
/// hardly changes for close ones, so that the liquid doesn't gain anything by clumping.
pub fn hold(q: f64) -> f64 {
    let far = libm::pow(q, 5.0);
    2.0 / 35.0 - far / 5.0 + far * q * q / 7.0
}

/// How strong the two parts of surface tension have to be for a tension of 1. `step.wgsl` describes
/// them.
pub struct Skin {
    /// What the stress along the surface is multiplied with.
    pub stress: f64,
    /// The sum of [`hold`] for a particle with liquid all around it.
    pub whole: f64,
    /// How strongly a particle holds on to its neighbours, for each unit that is missing of that.
    pub clasp: f64,
    /// How strongly it holds on to a solid that it wets completely.
    pub stick: f64,
}

impl Skin {
    /// How much of the tension is energy instead of stress. With less, drops lose particles, and
    /// with more they get stuck in shapes that aren't round.
    const HELD: f64 = 0.3;

    /// The parts are worked out for a flat surface of a square or cubic pattern. A real surface
    /// pulls more, because its outermost layers get closer to each other. This makes up for it. It
    /// comes from the wobbling drops in `tests/liquid/tension.rs`.
    fn packed<D: Dim>() -> f64 {
        if D::AXES == 2 { 0.62 } else { 0.55 }
    }

    pub fn new<D: Dim>(spacing: f64) -> Self {
        let steps = REACH as i32;
        let deep = if D::AXES == 2 { 0 } else { steps };
        let reach = f64::from(REACH);
        let norm = norm::<D>() / libm::pow(reach, D::AXES as f64);
        let (mut whole, mut missing) = (0.0, 0.0);
        let (mut gradient, mut along) = (0.0, 0.0);
        // The neighbours of a particle in the outermost layer, with the air at y above 0.
        for x in -steps..=steps {
            for y in -steps..=steps {
                for z in -deep..=deep {
                    let r = libm::sqrt(f64::from(x * x + y * y + z * z));
                    let q = r / reach;
                    if q >= 1.0 {
                        continue;
                    }
                    whole += hold(q);
                    if y > 0 {
                        missing += hold(q);
                    } else if r > 0.0 {
                        let steep = -norm * weight_slope(q) / (reach * r);
                        gradient -= steep * f64::from(y);
                        along += steep * f64::from(x * x);
                    }
                }
            }
        }
        let pull = Self::packed::<D>();
        Self {
            stress: pull * (1.0 - Self::HELD) / (gradient * along),
            whole,
            clasp: pull * Self::HELD * 2.0 / (spacing * missing * missing),
            stick: pull * Self::HELD / (spacing * missing),
        }
    }
}

/// How fast [`weight`] changes with `q`.
pub fn weight_slope(q: f64) -> f64 {
    if q < 0.5 {
        18.0 * q * q - 12.0 * q
    } else {
        -6.0 * (1.0 - q) * (1.0 - q)
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::{D2, D3};

    use super::*;

    /// All weights around a particle in a square or cubic pattern add up to 1.
    #[test]
    fn a_full_liquid_has_a_density_of_one() {
        let reach = f64::from(REACH);
        for (axes, norm, limit) in [(2, norm::<D2>(), 1e-3), (3, norm::<D3>(), 1e-3)] {
            let deep = if axes == 2 { 0..=0 } else { -2..=2 };
            let mut sum = 0.0;
            for x in -2..=2 {
                for y in -2..=2 {
                    for z in deep.clone() {
                        let squared = f64::from(x * x + y * y + z * z);
                        sum += weight(libm::sqrt(squared) / reach);
                    }
                }
            }
            sum *= norm / libm::pow(reach, f64::from(axes));
            println!("{axes}D: {sum}");
            assert!((sum - 1.0).abs() < limit, "{axes}D: {sum}");
        }
    }
}
