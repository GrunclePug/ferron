//! Formulas for strong and fast light: lasers, matter that light changes, and matter that changes in
//! time.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::{Atoms, Matter};

/// What atoms add to the permittivity for light of a `frequency` while light is weak: the real part
/// and the imaginary one, which is below 0 where they make light stronger. `ahead` is the share of
/// atoms by which there are more in level 2 than in level 1.
pub fn atoms_permittivity(atoms: &Atoms, ahead: f64, frequency: f64) -> [f64; 2] {
    let alone = Matter::Clear {
        permittivity: 1.0,
        conductivity: 0.0,
        poles: vec![atoms.pole()],
    };
    let [real, imaginary] = alone.permittivity(frequency);
    [-ahead * (real - 1.0), -ahead * imaginary]
}

/// How strong light of the right frequency gets in atoms, for each unit of time and if all are in
/// level 2: its energy grows by this factor. It fills glass with this `index` that holds the atoms
/// everywhere, and is much more narrow than the line of the atoms.
pub fn gain(atoms: &Atoms, index: f64) -> f64 {
    let turn = TAU * f64::from(atoms.frequency);
    f64::from(atoms.strength) * turn * turn / (f64::from(atoms.width) * index * index)
}

/// The rate equations of a laser with one mode: how many atoms are in each level, and how much light
/// there is. They are right if atoms forget the beat of the light much sooner than either changes.
/// The first correction for that is in them: light changes a little more slowly, because atoms lag
/// behind it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Laser {
    /// How fast light would get stronger if all atoms were in level 2, as in [`gain`] times the part
    /// of the light that is where the atoms are.
    pub gain: f64,
    /// What part of the light is lost in a unit of time: the output and all else.
    pub loss: f64,
    /// How wide the line of the atoms is, in radians for each unit of time. With infinity, the atoms
    /// don't lag behind.
    pub width: f64,
    /// How often an atom in level 0 is lifted.
    pub pump: f64,
    /// How long atoms stay in levels 3, 2 and 1.
    pub stays: [f64; 3],
}

/// What a [`Laser`] is doing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Lasing {
    /// The share of atoms in levels 1, 2 and 3.
    pub levels: [f64; 3],
    /// The energy of the light, divided by what the atoms could give if all were in level 2.
    pub light: f64,
}

impl Laser {
    /// By what share there have to be more atoms in level 2 than in level 1, so that light gains as
    /// much as it loses.
    pub fn balance(&self) -> f64 {
        self.loss / self.gain
    }

    /// The weakest pump that makes it shine, or infinity.
    pub fn threshold(&self) -> f64 {
        let [three, two, one] = self.stays;
        let ahead = self.balance();
        let rest = (1.0 - ahead) * (two - one) / ahead - three - 2.0 * one;
        if rest > 0.0 {
            1.0 / rest
        } else {
            f64::INFINITY
        }
    }

    /// How it shines when nothing changes any more. The power it loses, divided by what the atoms can
    /// give, is `loss * light`.
    pub fn steady(&self) -> Lasing {
        let [three, two, one] = self.stays;
        let around = |ahead: f64| (1.0 - ahead) / (1.0 / self.pump + three + 2.0 * one);
        let ahead = self.balance();
        let rate = around(ahead);
        let left = rate * (1.0 - one / two) - ahead / two;
        if left > 0.0 {
            return Lasing {
                levels: [rate * one, ahead + rate * one, rate * three],
                light: left / self.loss,
            };
        }
        // As many fall by themselves as are lifted.
        let rate = 1.0 / (1.0 / self.pump + three + two + one);
        Lasing {
            levels: [rate * one, rate * two, rate * three],
            light: 0.0,
        }
    }

    /// How often the light swings around its strength before it is steady, in turns for each unit of
    /// time, and how fast that fades, for a laser whose levels 1 and 3 are empty almost always.
    pub fn spikes(&self) -> [f64; 2] {
        let steady = self.steady();
        let sooner = self.gain * steady.light;
        let fades = 0.5 * (sooner + self.pump + 1.0 / self.stays[1]);
        let square = sooner * self.loss / (1.0 + self.loss / self.width) - fades * fades;
        [libm::sqrt(square.max(0.0)) / TAU, fades]
    }

    fn slope(&self, now: Lasing) -> Lasing {
        let [one, two, three] = now.levels;
        let falls = [
            three / self.stays[0],
            two / self.stays[1],
            one / self.stays[2],
        ];
        let gain = self.gain * (two - one);
        let changes = (gain - self.loss) / (1.0 + gain / self.width) * now.light;
        // What the light gets and what it loses comes from the atoms.
        let grows = changes + self.loss * now.light;
        let pumped = self.pump * (1.0 - one - two - three);
        Lasing {
            levels: [
                falls[1] + grows - falls[2],
                falls[0] - falls[1] - grows,
                pumped - falls[0],
            ],
            light: changes,
        }
    }

    /// What it does after a short `time` (Runge and Kutta's method).
    pub fn after(&self, now: Lasing, time: f64) -> Lasing {
        let add = |slope: Lasing, time: f64| Lasing {
            levels: std::array::from_fn(|i| now.levels[i] + time * slope.levels[i]),
            light: now.light + time * slope.light,
        };
        let a = self.slope(now);
        let b = self.slope(add(a, time / 2.0));
        let c = self.slope(add(b, time / 2.0));
        let d = self.slope(add(c, time));
        let mean = |a: f64, b: f64, c: f64, d: f64| (a + 2.0 * (b + c) + d) / 6.0;
        add(
            Lasing {
                levels: std::array::from_fn(|i| {
                    mean(a.levels[i], b.levels[i], c.levels[i], d.levels[i])
                }),
                light: mean(a.light, b.light, c.light, d.light),
            },
            time,
        )
    }
}

/// What becomes of the electric field of a wave when the permittivity of everything it is in jumps:
/// how strong it goes on, and how strong the one is that goes back (Morgenthaler 1958). Both have as
/// many turns for each length as before, and turn `sqrt(from / to)` times as fast.
pub fn time_jump(from: f64, to: f64) -> [f64; 2] {
    let ratio = from / to;
    let root = libm::sqrt(ratio);
    [(ratio + root) / 2.0, (ratio - root) / 2.0]
}

/// Follow the displacement and the magnetic field of a wave while the permittivity changes, from some
/// time on for some steps. Neither has jumps, and their size only follows the wave: `d' = -turn * b`
/// and `b' = turn * d / permittivity`, if the magnetic field is counted a quarter of a turn off.
fn follow(
    permittivity: impl Fn(f64) -> f64,
    start: f64,
    (step, steps): (f64, u32),
    turn: f64,
    mut now: [f64; 2],
) -> [f64; 2] {
    let slope = |time: f64, [d, b]: [f64; 2]| [-turn * b, turn * d / permittivity(time)];
    for i in 0..steps {
        let time = start + f64::from(i) * step;
        let add = |[d, b]: [f64; 2], part: f64| [now[0] + part * d, now[1] + part * b];
        let one = slope(time, now);
        let two = slope(time + step / 2.0, add(one, step / 2.0));
        let three = slope(time + step / 2.0, add(two, step / 2.0));
        let four = slope(time + step, add(three, step));
        let mean = |i: usize| (one[i] + 2.0 * (two[i] + three[i]) + four[i]) / 6.0;
        now = add([mean(0), mean(1)], step);
    }
    now
}

/// The same for a permittivity that changes in any way between two times: how strong the electric
/// field goes on and goes back. `wave` is the radians for each length, and light in empty space goes
/// at a `speed`. There have to be many `steps` for each turn.
pub fn time_change(
    permittivity: impl Fn(f64) -> f64,
    [start, end]: [f64; 2],
    wave: f64,
    speed: f64,
    steps: u32,
) -> [f64; 2] {
    let [from, to] = [start, end].map(|time| libm::sqrt(permittivity(time)));
    let step = ((end - start) / f64::from(steps), steps);
    let after = |now| follow(&permittivity, start, step, wave * speed, now);
    // A wave that goes on is `d = from * cos(wt), b = sin(wt)` and `i` times the same a quarter of a
    // turn later.
    let first = after([from, 0.0]);
    let second = after([0.0, -1.0]);
    let [a, b] = [first[0] / to, first[1]];
    let [c, d] = [second[0] / to, second[1]];
    let ahead = libm::hypot(a - d, b + c) / 2.0;
    let back = libm::hypot(a + d, b - c) / 2.0;
    [ahead * from / to, back * from / to]
}

/// How fast light gets stronger in a permittivity that swings everywhere at once, as
/// `usual + by * sin(2 pi frequency t)`: the logarithm of its field grows by this in each unit of
/// time (Floquet's theory). It is 0 outside of the gaps, where `wave * speed / sqrt(usual)` isn't near
/// a multiple of half the frequency in radians.
pub fn time_crystal(usual: f64, by: f64, frequency: f64, wave: f64, speed: f64) -> f64 {
    let permittivity = |time: f64| usual + by * libm::sin(TAU * frequency * time);
    let steps = 4000;
    let step = (1.0 / frequency / f64::from(steps), steps);
    let once = |now| follow(permittivity, 0.0, step, wave * speed, now);
    let half = (once([1.0, 0.0])[0] + once([0.0, 1.0])[1]).abs() / 2.0;
    if half > 1.0 {
        libm::acosh(half) * frequency
    } else {
        0.0
    }
}

/// How strong light of twice the frequency gets behind some length of matter with a
/// [`square`](crate::Rich::square), while the first one stays as strong as it was.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Doubling {
    /// The amplitude of the first light.
    pub amplitude: f64,
    /// Its radians for each unit of length in empty space.
    pub wave: f64,
    /// What the matter does.
    pub square: f64,
    /// The indices for the first light and for twice its frequency.
    pub index: [f64; 2],
}

impl Doubling {
    /// By how many radians for each length the new light is ahead of what makes it.
    pub fn mismatch(&self) -> f64 {
        2.0 * self.wave * (self.index[1] - self.index[0])
    }

    /// How long it is until new light cancels out what there is.
    pub fn flip(&self) -> f64 {
        PI / self.mismatch().abs()
    }

    /// How much the amplitude would grow for each length if both kept in step.
    pub fn slope(&self) -> f64 {
        self.wave * self.square * self.amplitude * self.amplitude / (2.0 * self.index[1])
    }

    /// The amplitude after a length.
    pub fn after(&self, length: f64) -> f64 {
        let half = self.mismatch() / 2.0;
        if (half * length).abs() < 1e-9 {
            self.slope() * length
        } else {
            self.slope() * (libm::sin(half * length) / half).abs()
        }
    }

    /// The same if the matter is turned around after every [`Doubling::flip`], for many of them.
    pub fn after_flipping(&self, length: f64) -> f64 {
        self.slope() * length / FRAC_PI_2
    }

    /// The same if both are in step and the first light gets weaker, for equal indices.
    pub fn after_all(&self, length: f64) -> f64 {
        self.amplitude * libm::tanh(self.slope() * length / self.amplitude)
    }
}

/// A beam between two flat plates, or a sheet of light, that keeps its shape in matter with a
/// [`kerr`](crate::Rich::kerr) above 0, with its electric field along the sheet: how fast it falls to
/// both sides as `1 / cosh(this * x)`, and its radians for each length ahead.
///
/// It has an `amplitude`, the matter an `index` for weak light, and `wave` is the radians for each
/// length in empty space. It is exact but for light of three times the frequency.
pub fn sheet_soliton(index: f64, kerr: f64, amplitude: f64, wave: f64) -> [f64; 2] {
    let narrow = wave * amplitude * libm::sqrt(0.375 * kerr);
    [narrow, libm::hypot(wave * index, narrow)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lasers_end_where_they_are_steady() {
        let mut laser = Laser {
            gain: 0.16,
            loss: 0.01,
            width: 0.3,
            pump: 0.0,
            stays: [20.0, 2000.0, 30.0],
        };
        let weakest = laser.threshold();
        for (times, shines) in [(0.9, false), (1.1, true), (3.0, true)] {
            laser.pump = times * weakest;
            let mut now = Lasing {
                light: 1e-6,
                ..Lasing::default()
            };
            for _ in 0..60_000 {
                now = laser.after(now, 1.0);
            }
            let steady = laser.steady();
            assert_eq!(steady.light > 0.0, shines);
            assert!((now.light - steady.light).abs() < 1e-3 * steady.light + 1e-9);
            for (now, steady) in now.levels.iter().zip(steady.levels) {
                assert!((now - steady).abs() < 1e-6, "{now} {steady}");
            }
        }
    }

    #[test]
    fn sudden_changes_are_the_limit_of_fast_ones() {
        for (from, to) in [(1.0, 4.0), (4.0, 1.0), (2.0, 2.0)] {
            let sudden = time_jump(from, to);
            let step = |time: f64| if time < 1.0 { from } else { to };
            let got = time_change(step, [0.0, 2.0], 1.0, 1.0, 20_000);
            for (got, sudden) in got.iter().zip(sudden) {
                assert!((got - sudden.abs()).abs() < 1e-3, "{got} {sudden}");
            }
        }
        // A slow change sends nothing back, and the number of photons stays: the energy grows as the
        // frequency does.
        let slow = |time: f64| 2.0 + libm::tanh(time);
        let [through, back] = time_change(slow, [-20.0, 20.0], 60.0, 1.0, 100_000);
        assert!(back < 1e-6);
        let energy = 3.0 * through * through;
        assert!((energy - libm::sqrt(1.0 / 3.0)).abs() < 1e-3, "{energy}");
    }

    #[test]
    fn swinging_matter_makes_light_grow_in_its_gap() {
        // In the middle of the first gap, matter swings twice as fast as light. For weak swings, the
        // field grows by `by / usual / 4` for each radian of the light there.
        let (usual, by, frequency) = (2.0, 0.02, 0.2);
        let turn = PI * frequency;
        let wave = turn * libm::sqrt(usual);
        let grows = time_crystal(usual, by, frequency, wave, 1.0);
        assert!(
            (grows / (by * turn / (4.0 * usual)) - 1.0).abs() < 1e-3,
            "{grows}"
        );
        assert_eq!(time_crystal(usual, by, frequency, 1.1 * wave, 1.0), 0.0);
    }
}
