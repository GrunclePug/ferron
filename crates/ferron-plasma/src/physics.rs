//! What magnetised gas does at one place, on the processor: the reference for `physics_slow.wgsl`
//! and `physics_fast.wgsl`.
//!
//! Vectors have their part across a face first. In fast gas, `speed` is `γv` instead of `v`, so that
//! no three numbers are faster than light. Everything there is in units of the speed of light, as
//! seen by somebody at rest in flat space.

use crate::real::Real;
use crate::settings::Solver;

/// What gas is made of, and what numbers it can't leave.
#[derive(Clone, Copy, Debug)]
pub struct Law<R> {
    /// Ratio of the specific heats.
    pub heat_ratio: R,
    /// If it can be about as fast as light.
    pub fast: bool,
    /// The least density and pressure.
    pub least: [R; 2],
    /// Below this share of the whole energy, heat comes from the entropy.
    pub trust: R,
    /// The largest `γv`.
    pub fastest: R,
}

/// Gas and field at a place.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct State<R = f64> {
    pub density: R,
    pub pressure: R,
    pub speed: [R; 3],
    pub field: [R; 3],
}

/// Mass, momentum along three axes, energy without that of the mass, and entropy times mass. For a
/// flow of these, two more follow: what the field along the second and third axis does.
pub type Amounts<R> = [R; 8];

pub fn dot<R: Real>(a: [R; 3], b: [R; 3]) -> R {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Numbers of fast gas that are needed again and again.
struct Fast<R> {
    /// The Lorentz factor.
    gamma: R,
    /// The field that the gas sees, along time and space, and its square.
    time: R,
    seen: [R; 3],
    square: R,
    /// Heat that flows with the mass: `Γ/(Γ-1) p`.
    heat: R,
}

impl<R: Real> Law<R> {
    fn half() -> R {
        R::of(0.5)
    }

    fn one() -> R {
        R::of(1.0)
    }

    /// `Γ/(Γ-1)`.
    fn enthalpy(&self) -> R {
        self.heat_ratio / (self.heat_ratio - Self::one())
    }

    fn fast(&self, q: &State<R>) -> Fast<R> {
        let gamma = (Self::one() + dot(q.speed, q.speed)).sqrt();
        let time = dot(q.speed, q.field);
        let seen = std::array::from_fn(|k| (q.field[k] + time * q.speed[k]) / gamma);
        Fast {
            gamma,
            time,
            seen,
            square: (dot(q.field, q.field) + time * time) / (gamma * gamma),
            heat: self.enthalpy() * q.pressure,
        }
    }

    /// `p / ρ^Γ`.
    pub fn entropy(&self, q: &State<R>) -> R {
        q.pressure / q.density.pow(self.heat_ratio)
    }

    /// How much there is in a volume. The last two are the field.
    pub fn amounts(&self, q: &State<R>) -> Amounts<R> {
        let (u, b) = (q.speed, q.field);
        let half = Self::half();
        if !self.fast {
            let m = q.density;
            let energy =
                q.pressure / (self.heat_ratio - Self::one()) + half * (m * dot(u, u) + dot(b, b));
            let entropy = m * self.entropy(q);
            return [m, m * u[0], m * u[1], m * u[2], energy, entropy, b[1], b[2]];
        }
        let f = self.fast(q);
        let mass = q.density * f.gamma;
        let slide = dot(u, u);
        let moving = (
            mass + f.heat * f.gamma,
            dot(b, b) / f.gamma,
            f.time / f.gamma,
        );
        let momentum = |k: usize| (moving.0 + moving.1) * u[k] - moving.2 * b[k];
        let energy = mass * slide / (Self::one() + f.gamma) + f.heat * f.gamma * f.gamma
            - q.pressure
            + half * dot(b, b)
            + half * (dot(b, b) * slide - f.time * f.time) / (f.gamma * f.gamma);
        [
            mass,
            momentum(0),
            momentum(1),
            momentum(2),
            energy,
            mass * self.entropy(q),
            b[1],
            b[2],
        ]
    }

    /// How much goes through a face.
    pub fn flow(&self, q: &State<R>) -> Amounts<R> {
        let (u, b) = (q.speed, q.field);
        let half = Self::half();
        if !self.fast {
            let mass = q.density * u[0];
            let all = q.pressure + half * dot(b, b);
            let work = dot(u, b);
            let energy = u[0] * (self.enthalpy() * q.pressure + half * q.density * dot(u, u))
                + (u[0] * dot(b, b) - b[0] * work);
            return [
                mass,
                mass * u[0] - b[0] * b[0] + all,
                mass * u[1] - b[0] * b[1],
                mass * u[2] - b[0] * b[2],
                energy,
                mass * self.entropy(q),
                u[0] * b[1] - u[1] * b[0],
                u[0] * b[2] - u[2] * b[0],
            ];
        }
        let f = self.fast(q);
        let v: [R; 3] = u.map(|part| part / f.gamma);
        let mass = q.density * u[0];
        let all = q.pressure + half * f.square;
        let carried = mass + f.heat * u[0] + dot(b, b) * v[0] / f.gamma;
        let turned = f.time / f.gamma;
        let push = |k: usize| carried * u[k] - turned * b[k] * v[0] - f.seen[k] * b[0] / f.gamma;
        let energy = mass * dot(u, u) / (Self::one() + f.gamma)
            + f.heat * f.gamma * u[0]
            + (dot(b, b) * v[0] - turned * b[0]);
        [
            mass,
            push(0) + all,
            push(1),
            push(2),
            energy,
            mass * self.entropy(q),
            v[0] * b[1] - v[1] * b[0],
            v[0] * b[2] - v[2] * b[0],
        ]
    }

    /// The slowest and the fastest wave across a face.
    pub fn waves(&self, q: &State<R>) -> [R; 2] {
        let one = Self::one();
        if !self.fast {
            let sound = self.heat_ratio * q.pressure / q.density;
            let b = q.field.map(|part| part * part / q.density);
            let across = b[1] + b[2];
            let less = sound - b[0] - across;
            let root = (less * less + R::of(4.0) * sound * across).sqrt();
            let speed = (Self::half() * (sound + b[0] + across + root)).sqrt();
            return [q.speed[0] - speed, q.speed[0] + speed];
        }
        let f = self.fast(q);
        let sound = self.heat_ratio * q.pressure / (q.density + f.heat);
        let field = f.square / (q.density + f.heat + f.square);
        // The faster of both together, in all directions as if across the field.
        let square = (sound + field - sound * field).min(one);
        let v = q.speed[0] / f.gamma;
        let slow = one / (f.gamma * f.gamma);
        let below = slow + (one - slow) * (one - square);
        let root = (square * slow * (below - v * v * (one - square))).max(R::of(0.0));
        let root = root.sqrt();
        [
            (v * (one - square) - root) / below,
            (v * (one - square) + root) / below,
        ]
    }

    /// What goes through a face between two states that share the field across it, seen from a face
    /// that moves with `way`.
    pub fn exchange(
        &self,
        solver: Solver,
        left: &State<R>,
        right: &State<R>,
        way: R,
    ) -> Amounts<R> {
        let zero = R::of(0.0);
        let [a, b] = [self.waves(left), self.waves(right)];
        let low = a[0].min(b[0]);
        let high = a[1].max(b[1]);
        if solver == Solver::Full && !self.fast {
            return crate::fan::slow(self, left, right, [low, high]);
        }
        let (ul, ur) = (self.amounts(left), self.amounts(right));
        // Where most of what the gas weighs is field, the waves in between are too close together to
        // tell them apart, and only add noise.
        if solver == Solver::Full
            && !(self.is_empty(left) || self.is_empty(right))
            && let Some(flow) = crate::fan::fast(self, left, right, [low, high], way)
        {
            // No more goes through than what is on both sides could bring. If it does, something was
            // divided by almost nothing.
            let most = R::of(10.0) * (ul[0] + ul[4] + ur[0] + ur[4]);
            if flow[..5].iter().all(|part| part.abs() <= most) {
                return flow;
            }
        }
        let (low, high) = ((low - way).min(zero), (high - way).max(zero));
        let (fl, fr) = (self.flow(left), self.flow(right));
        std::array::from_fn(|k| {
            let (l, r) = (fl[k] - way * ul[k], fr[k] - way * ur[k]);
            (high * l - low * r + high * low * (ur[k] - ul[k])) / (high - low)
        })
    }

    /// Gas from what there is in a volume.
    pub fn recover(&self, amounts: &[R; 6], field: [R; 3]) -> (State<R>, bool) {
        let (zero, one, half) = (R::of(0.0), Self::one(), Self::half());
        let [mass, x, y, z, energy, entropy] = *amounts;
        let less = self.heat_ratio - one;
        let least = self.least;
        if !self.fast {
            let density = mass.max(least[0]);
            let speed = [x, y, z].map(|part| part / density);
            let heat = energy - half * (density * dot(speed, speed) + dot(field, field));
            let mut pressure = less * heat;
            // Heat that is a tiny part of the energy is nothing but rounding.
            let cold = heat < self.trust * energy;
            if cold {
                pressure = entropy.max(zero) / density * density.pow(self.heat_ratio);
            }
            let found = State {
                density,
                pressure: pressure.max(least[1]),
                speed,
                field,
            };
            return (found, cold);
        }
        let mass = mass.max(least[0]);
        let r = [x, y, z].map(|part| part / mass);
        let q = energy / mass;
        let root = mass.sqrt();
        let b = field.map(|part| part / root);
        let solve = Recover {
            law: *self,
            mass,
            energy: q,
            entropy: (entropy / mass).max(zero),
            r,
            b,
            along: dot(r, b),
            across: {
                let cross = [
                    r[1] * b[2] - r[2] * b[1],
                    r[2] * b[0] - r[0] * b[2],
                    r[0] * b[1] - r[1] * b[0],
                ];
                dot(cross, cross)
            },
        };
        let mut found = solve.gas(solve.root(false), false);
        let heat = found.pressure / less;
        let cold = heat < self.trust * energy.max(half * dot(field, field));
        if cold {
            found = solve.gas(solve.root(true), true);
        }
        found.field = field;
        if found.density < least[0] {
            found.pressure = found.pressure.max(least[1]);
            found = self.loaded(found, least[0], [x, y, z]);
        }
        (self.bounded(found), cold)
    }

    /// Fast gas that got heavier without getting more momentum, so that it is slower. If it kept its
    /// speed, almost empty places would push their surroundings harder and harder.
    pub fn loaded(&self, q: State<R>, density: R, momentum: [R; 3]) -> State<R> {
        let (zero, half) = (R::of(0.0), R::of(0.5));
        let heavy = density + self.heat_ratio / (self.heat_ratio - R::of(1.0)) * q.pressure;
        let strong = dot(q.field, q.field);
        let part = if strong > zero {
            dot(momentum, q.field) / strong
        } else {
            zero
        };
        let along = q.field.map(|b| part * b);
        let across: [R; 3] = std::array::from_fn(|k| momentum[k] - along[k]);
        let (a, b) = (dot(along, along), dot(across, across));
        // `γ²` times what it weighs.
        let (mut low, mut high) = (heavy, heavy + dot(momentum, momentum).sqrt());
        for _ in 0..50 {
            let all = half * (low + high);
            let more = all + strong;
            if all - heavy - a / all - b * all / (more * more) > zero {
                high = all;
            } else {
                low = all;
            }
        }
        let gamma = (high / heavy).sqrt();
        State {
            density,
            speed: std::array::from_fn(|k| gamma * (along[k] / high + across[k] / (high + strong))),
            ..q
        }
    }

    /// If most of what fast gas weighs is field.
    pub fn is_empty(&self, q: &State<R>) -> bool {
        let f = self.fast(q);
        f.square > q.density + f.heat
    }

    /// As much gas with the same pressure that is only as fast as its energy allows.
    pub fn slowed(&self, q: State<R>, energy: R) -> State<R> {
        let mass = self.amounts(&q)[0];
        let with = |share: R| {
            let speed = q.speed.map(|part| share * part);
            State {
                density: mass / (R::of(1.0) + dot(speed, speed)).sqrt(),
                speed,
                ..q
            }
        };
        let (mut low, mut high) = (R::of(0.0), R::of(1.0));
        for _ in 0..50 {
            let share = R::of(0.5) * (low + high);
            if self.amounts(&with(share))[4] > energy {
                high = share;
            } else {
                low = share;
            }
        }
        with(low)
    }

    /// Gas within the limits.
    pub fn bounded(&self, mut q: State<R>) -> State<R> {
        q.density = q.density.max(self.least[0]);
        q.pressure = q.pressure.max(self.least[1]);
        if self.fast {
            let speed = dot(q.speed, q.speed).sqrt();
            if speed > self.fastest {
                q.speed = q.speed.map(|part| part * (self.fastest / speed));
            }
        }
        q
    }
}

/// Finding the gas from mass, momentum and energy as in Kastaun, Kalinani and Ciolfi (2021): the one
/// root of a function that always has exactly one.
struct Recover<R> {
    law: Law<R>,
    mass: R,
    /// Energy for each mass.
    energy: R,
    entropy: R,
    /// Momentum, and field, for each mass.
    r: [R; 3],
    b: [R; 3],
    /// How much of one goes along the other, and the square of what goes across.
    along: R,
    across: R,
}

/// What follows from a guess.
struct Guess<R> {
    gamma: R,
    density: R,
    /// Heat for each mass.
    heat: R,
    /// The function whose root is wanted.
    off: R,
}

impl<R: Real> Recover<R> {
    fn guess(&self, mu: R, by_entropy: bool) -> Guess<R> {
        let (zero, one, half) = (R::of(0.0), R::of(1.0), R::of(0.5));
        let less = self.law.heat_ratio - one;
        let square = dot(self.b, self.b);
        let x = one / (one + mu * square);
        let r = dot(self.r, self.r);
        let momentum = r * x * x + mu * x * (one + x) * self.along * self.along;
        let energy = self.energy - half * (square + mu * mu * x * x * self.across);
        // Never so fast that there is no number for it.
        let most = r.min(R::of(4.0) * self.law.fastest * self.law.fastest);
        let speed = (mu * mu * momentum).min(most / (one + most));
        let gamma = one / (one - speed).sqrt();
        let density = self.mass / gamma;
        let left = energy - mu * momentum;
        let heat = if by_entropy {
            self.entropy * density.pow(less) / less
        } else {
            (gamma * left + speed * gamma * gamma / (one + gamma)).max(zero)
        };
        let push = less * heat / (one + heat);
        let mut whole = (one + push) * (one + heat) / gamma;
        if !by_entropy {
            whole = whole.max((one + push) * (one + left));
        }
        Guess {
            gamma,
            density,
            heat,
            off: mu - one / (whole + momentum * mu),
        }
    }

    /// `1 / (γ h)`.
    fn root(&self, by_entropy: bool) -> R {
        let (one, half) = (R::of(1.0), R::of(0.5));
        let square = dot(self.b, self.b);
        // No root is above this, because at least the momentum along the field stays.
        let kept = if square > R::of(0.0) {
            (self.along * self.along / square).min(dot(self.r, self.r))
        } else {
            dot(self.r, self.r)
        };
        let mut high = one / (one + kept).sqrt();
        let mut above = self.guess(high, by_entropy).off;
        if above <= R::of(0.0) {
            // No gas has so little energy. What comes of this is left to the entropy.
            return high;
        }
        let mut low = R::of(0.0);
        let mut below = self.guess(low, by_entropy).off;
        let mut side = 0;
        // The Illinois way: a line between both ends, and half the weight of one that stays.
        for _ in 0..60 {
            let mu = (low * above - high * below) / (above - below);
            let off = self.guess(mu, by_entropy).off;
            if off.abs() <= R::of(1e-15) * mu || high - low <= R::of(1e-15) * high {
                return mu;
            }
            if off > R::of(0.0) {
                (high, above) = (mu, off);
                if side == 1 {
                    below *= half;
                }
                side = 1;
            } else {
                (low, below) = (mu, off);
                if side == -1 {
                    above *= half;
                }
                side = -1;
            }
        }
        half * (low + high)
    }

    fn gas(&self, mu: R, by_entropy: bool) -> State<R> {
        let one = R::of(1.0);
        let Guess {
            gamma,
            density,
            heat,
            ..
        } = self.guess(mu, by_entropy);
        let x = one / (one + mu * dot(self.b, self.b));
        State {
            density,
            pressure: (self.law.heat_ratio - one) * density * heat,
            speed: std::array::from_fn(|k| {
                gamma * mu * x * (self.r[k] + mu * self.along * self.b[k])
            }),
            field: self.b,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAW: Law<f64> = Law {
        heat_ratio: 4.0 / 3.0,
        fast: true,
        least: [1e-5, 1e-8],
        trust: 1e-3,
        fastest: 50.0,
    };

    /// Gas of all kinds, from slow and dense to fast and thin, with weak and strong fields.
    fn all() -> impl Iterator<Item = State<f64>> {
        let kinds = [1e-6, 1e-3, 1.0, 100.0];
        kinds.into_iter().flat_map(move |pressure| {
            kinds.into_iter().flat_map(move |strong| {
                [0.0, 0.1, 3.0, 40.0].map(|fast| State {
                    density: 1.0,
                    pressure,
                    speed: [0.8 * fast, -0.6 * fast, 0.0],
                    field: [strong, 0.3 * strong, -0.5 * strong],
                })
            })
        })
    }

    #[test]
    fn gas_comes_back_from_what_there_is() {
        let mut worst = [0.0_f64; 2];
        for q in all() {
            let (found, _) = LAW.recover(&LAW.amounts(&q)[..6].try_into().unwrap(), q.field);
            worst[0] = worst[0].max(libm::fabs(found.density / q.density - 1.0));
            for (a, b) in found.speed.iter().zip(q.speed) {
                worst[1] = worst[1].max(libm::fabs(a - b) / (1.0 + libm::fabs(b)));
            }
        }
        println!("density off by {:.1e}, speed by {:.1e}", worst[0], worst[1]);
        assert!(worst[0] < 1e-6 && worst[1] < 1e-6);
    }

    #[test]
    fn more_mass_brings_no_momentum() {
        for q in all() {
            let u = LAW.amounts(&q);
            let more = LAW.loaded(q, 7.0, [u[1], u[2], u[3]]);
            let v = LAW.amounts(&more);
            assert_eq!(more.density, 7.0);
            for k in 1..4 {
                assert!(libm::fabs(v[k] - u[k]) < 1e-9 * (1.0 + u[4]), "{q:?}");
            }
            assert!(dot(more.speed, more.speed) <= dot(q.speed, q.speed) * (1.0 + 1e-9));
        }
    }

    #[test]
    fn slower_gas_has_the_energy_it_may_have() {
        for q in all().filter(|q| dot(q.speed, q.speed) > 0.0) {
            let rest = State {
                speed: [0.0; 3],
                ..q
            };
            let u = LAW.amounts(&q);
            let low = LAW.amounts(&rest)[4];
            let may = low + 0.3 * (u[4] - low);
            let v = LAW.amounts(&LAW.slowed(q, may));
            assert!(libm::fabs(v[4] / may - 1.0) < 1e-9, "{q:?}");
            assert!(libm::fabs(v[0] / u[0] - 1.0) < 1e-12);
        }
    }

    /// Whatever comes out of a step, the gas that is made of it is within the limits.
    #[test]
    fn impossible_gas_becomes_possible() {
        for mass in [-1.0, 0.0, 1e-9, 1.0] {
            for momentum in [0.0, 1e-3, 5.0, 1e4] {
                for energy in [-3.0, 0.0, 1e-6, 2.0] {
                    let u = [mass, momentum, -momentum, 0.0, energy, 1e-3];
                    let (q, _) = LAW.recover(&u, [0.0, 0.2, 0.0]);
                    let fast = dot(q.speed, q.speed).sqrt();
                    assert!(q.density >= 1e-5 && q.pressure >= 1e-8, "{u:?}: {q:?}");
                    assert!(fast <= 50.0 * (1.0 + 1e-9), "{u:?}: {q:?}");
                }
            }
        }
    }
}
