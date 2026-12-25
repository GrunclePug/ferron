//! Light with polarisation on its way through gas.
//!
//! Four numbers say how bright light is and how it swings: `I` all of it, `Q` and `U` along lines,
//! and `V` in circles. Gas adds light, takes some away, and turns what swings along one line into
//! light along another line (Faraday rotation) or in circles (Faraday conversion).
//!
//! The axes follow the International Astronomical Union: looking at the sky with north up, `Q` is
//! positive for light that swings north and south, `U` for north-east and south-west, with east on
//! the left, and `V` for light that turns against the clock.

/// What gas does to light on each unit of length: `dS/ds = j - K S`, where
///
/// ```text
///     ⎡ αI  αQ  αU  αV ⎤
/// K = ⎢ αQ  αI  ρV −ρU ⎥
///     ⎢ αU −ρV  αI  ρQ ⎥
///     ⎣ αV  ρU −ρQ  αI ⎦
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Medium {
    /// New light: `jI`, `jQ`, `jU` and `jV`.
    pub emission: [f64; 4],
    /// Light that is taken away: `αI`, `αQ`, `αU` and `αV`.
    pub absorption: [f64; 4],
    /// How fast polarisation turns: `ρQ`, `ρU` and `ρV`.
    pub rotation: [f64; 3],
}

impl Medium {
    /// The same gas for axes that are turned: `twice` is the cosine and sine of two times the angle
    /// from the old north to where the axis of this gas points.
    pub fn turned(mut self, twice: [f64; 2]) -> Self {
        let turn = |[q, u]: [f64; 2]| [q * twice[0] - u * twice[1], q * twice[1] + u * twice[0]];
        for part in [&mut self.emission, &mut self.absorption] {
            [part[1], part[2]] = turn([part[1], part[2]]);
        }
        [self.rotation[0], self.rotation[1]] = turn([self.rotation[0], self.rotation[1]]);
        self
    }

    /// Light that went through gas of this `length`.
    ///
    /// Half of the turning, then what the gas adds and takes, then the other half (Strang 1968).
    /// Each part is exact, so no step is too long to be stable [201].
    pub fn pass(&self, light: [f64; 4], length: f64) -> [f64; 4] {
        let half = 0.5 * length;
        self.turn(self.glow(self.turn(light, half), length), half)
    }

    /// `dp/ds = ρ × p`, by the formula of Rodrigues.
    fn turn(&self, [i, q, u, v]: [f64; 4], length: f64) -> [f64; 4] {
        let [x, y, z] = self.rotation;
        let size = libm::sqrt(x * x + y * y + z * z);
        if size * length == 0.0 {
            return [i, q, u, v];
        }
        let (x, y, z) = (x / size, y / size, z / size);
        let (sin, cos) = libm::sincos(size * length);
        let along = (x * q + y * u + z * v) * (1.0 - cos);
        [
            i,
            q * cos + (y * v - z * u) * sin + x * along,
            u * cos + (z * q - x * v) * sin + y * along,
            v * cos + (x * u - y * q) * sin + z * along,
        ]
    }

    /// New light and light that is taken away, without any turning.
    fn glow(&self, light: [f64; 4], length: f64) -> [f64; 4] {
        let [all, x, y, z] = self.absorption;
        let size = libm::sqrt(x * x + y * y + z * z);
        let way = if size > 0.0 {
            [x / size, y / size, z / size]
        } else {
            [1.0, 0.0, 0.0]
        };
        // Light that swings along the absorption or against it fades at its own rate. What swings
        // across both fades like all of it.
        let split = |s: [f64; 4]| {
            let along = way[0] * s[1] + way[1] * s[2] + way[2] * s[3];
            [
                s[0] + along,
                s[0] - along,
                s[1] - way[0] * along,
                s[2] - way[1] * along,
                s[3] - way[2] * along,
            ]
        };
        let (old, new) = (split(light), split(self.emission));
        let rates = [all + size, all - size, all, all, all];
        let made: [f64; 5] = std::array::from_fn(|part| {
            let depth = rates[part] * length;
            // (1 - e^-τ) / τ
            let share = if depth.abs() < 1e-8 {
                1.0 - 0.5 * depth
            } else {
                -libm::expm1(-depth) / depth
            };
            old[part] * libm::exp(-depth) + new[part] * length * share
        });
        let along = 0.5 * (made[0] - made[1]);
        [
            0.5 * (made[0] + made[1]),
            made[2] + way[0] * along,
            made[3] + way[1] * along,
            made[4] + way[2] * along,
        ]
    }
}

/// How much of the light swings along a line, from 0 to 1.
pub fn linear_share([i, q, u, _]: [f64; 4]) -> f64 {
    libm::hypot(q, u) / i
}

/// The angle along which light swings, from north towards east, in radians between -π/2 and π/2.
pub fn swing([_, q, u, _]: [f64; 4]) -> f64 {
    0.5 * libm::atan2(u, q)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gas that adds and takes light, the first test of Mościbrodzka and Gammie (2018), against
    /// its solution (appendix C of Dexter 2016). A single step is exact.
    #[test]
    fn constant_gas_without_rotation_has_a_formula() {
        let medium = Medium {
            emission: [2.0, 1.0, 0.0, 0.0],
            absorption: [1.0, 1.2, 0.0, 0.0],
            ..Medium::default()
        };
        for length in [0.1, 1.0, 3.0] {
            // The two ways to swing fade on their own.
            let mode = |j: f64, k: f64| j * (1.0 - libm::exp(-k * length)) / k;
            let (plus, minus) = (mode(3.0, 2.2), mode(1.0, -0.2));
            let [i, q, u, v] = medium.pass([0.0; 4], length);
            let error = (i - 0.5 * (plus + minus))
                .abs()
                .max((q - 0.5 * (plus - minus)).abs());
            assert!(
                error < 1e-14 && u == 0.0 && v == 0.0,
                "{length}: {error:.1e}"
            );
        }
    }

    /// Gas that only adds light and turns it, the second test, against its solution. The error of
    /// many steps shrinks with their square.
    #[test]
    fn rotation_converges_to_its_formula() {
        let (rho_q, rho_v) = (10.0, -4.0);
        let medium = Medium {
            emission: [0.0, 0.1, 0.1, 0.1],
            rotation: [rho_q, 0.0, rho_v],
            ..Medium::default()
        };
        let known = |s: f64| {
            let rho = libm::hypot(rho_q, rho_v);
            let j = 0.1;
            let (sin, cos) = libm::sincos(rho * s);
            let same = j * (rho_q + rho_v) * s / (rho * rho);
            let cross = j * (rho_v - rho_q) / (rho * rho);
            [
                rho_q * same + cross * rho_v * sin / rho - j * rho_v * (1.0 - cos) / (rho * rho),
                cross * (1.0 - cos) + j * sin / rho,
                rho_v * same - cross * rho_q * sin / rho + j * rho_q * (1.0 - cos) / (rho * rho),
            ]
        };
        let error = |steps: u32| {
            let step = 3.0 / f64::from(steps);
            let (mut light, mut worst) = ([0.0; 4], 0.0_f64);
            for index in 1..=steps {
                light = medium.pass(light, step);
                let right = known(step * f64::from(index));
                for part in 0..3 {
                    worst = worst.max((light[part + 1] - right[part]).abs());
                }
            }
            worst
        };
        let (coarse, fine) = (error(100), error(200));
        println!("rotation: {coarse:.1e} with 100 steps, {fine:.1e} with 200");
        assert!(coarse < 2e-4 && (3.7..4.3).contains(&(coarse / fine)));
    }

    /// Turning the axes of the gas is the same as turning those of the light.
    #[test]
    fn axes_can_be_turned() {
        let medium = Medium {
            emission: [1.0, 0.4, 0.0, 0.1],
            absorption: [0.5, 0.2, 0.0, 0.03],
            rotation: [0.7, 0.0, 2.0],
        };
        let (sin, cos) = libm::sincos(0.8);
        let [i, q, u, v] = medium.pass([0.0; 4], 0.9);
        let turned = medium.turned([cos, sin]).pass([0.0; 4], 0.9);
        let wanted = [i, q * cos - u * sin, q * sin + u * cos, v];
        for part in 0..4 {
            assert!((turned[part] - wanted[part]).abs() < 1e-15);
        }
        assert!((swing(turned) - swing([i, q, u, v]) - 0.4).abs() < 1e-14);
        assert!((linear_share(turned) - linear_share([i, q, u, v])).abs() < 1e-14);
    }
}
