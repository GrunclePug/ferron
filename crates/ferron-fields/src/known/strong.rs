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

/// The same laser with places in which the light is brighter than in others. In the dark parts of a
/// standing wave atoms stay lifted and are of no use, so less light comes out (Tang, Statz and deMars
/// 1963).
#[derive(Clone, Debug, PartialEq)]
pub struct Uneven {
    /// The laser. Its gain is for the mean brightness where the atoms are.
    pub laser: Laser,
    /// How bright it is in places that have the same number of atoms each, compared with the mean.
    pub bright: Vec<f64>,
    /// The share of atoms in levels 1, 2 and 3 in each place.
    pub levels: Vec<[f64; 3]>,
    /// As in [`Lasing`].
    pub light: f64,
}

impl Uneven {
    /// A laser in the dark, with all atoms at rest.
    pub fn new(laser: Laser, bright: Vec<f64>) -> Self {
        let levels = vec![[0.0; 3]; bright.len()];
        Self {
            laser,
            bright,
            levels,
            light: 0.0,
        }
    }

    /// The share of all atoms in levels 1, 2 and 3.
    pub fn all(&self) -> [f64; 3] {
        let count = self.levels.len() as f64;
        std::array::from_fn(|i| self.levels.iter().map(|levels| levels[i]).sum::<f64>() / count)
    }

    /// How levels and light change, for some that are there.
    fn slope(&self, levels: &[[f64; 3]], light: f64) -> (Vec<[f64; 3]>, f64) {
        let count = levels.len() as f64;
        let places = levels.iter().zip(&self.bright);
        let gain = places
            .map(|([one, two, _], bright)| self.laser.gain * bright * (two - one))
            .sum::<f64>()
            / count;
        // Atoms lag behind the light, as in `Laser::slope`.
        let lag = 1.0 + gain / self.laser.width;
        let changes = (gain - self.laser.loss) / lag * light;
        let given = if gain == 0.0 {
            light
        } else {
            (changes + self.laser.loss * light) / gain
        };
        let slopes = levels.iter().zip(&self.bright);
        let slopes = slopes.map(|(&[one, two, three], bright)| {
            let own = Laser {
                gain: self.laser.gain * bright,
                loss: 0.0,
                width: f64::INFINITY,
                ..self.laser
            };
            let now = Lasing {
                levels: [one, two, three],
                light: given,
            };
            own.slope(now).levels
        });
        (slopes.collect(), changes)
    }

    /// Go on for a short `time` (Runge and Kutta's method).
    pub fn go(&mut self, time: f64) {
        let mut sums = (self.levels.clone(), self.light);
        let mut now = (self.levels.clone(), self.light);
        for (ahead, weight) in [(0.5, 1.0), (0.5, 2.0), (1.0, 2.0), (0.0, 1.0)] {
            let (slopes, slope) = self.slope(&now.0, now.1);
            now.1 = self.light + ahead * time * slope;
            sums.1 += weight / 6.0 * time * slope;
            for (i, slopes) in slopes.iter().enumerate() {
                for (level, slope) in slopes.iter().enumerate() {
                    now.0[i][level] = self.levels[i][level] + ahead * time * slope;
                    sums.0[i][level] += weight / 6.0 * time * slope;
                }
            }
        }
        (self.levels, self.light) = sums;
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

    /// The amplitudes of both after each of `parts` equal parts of a length, while the first light gets
    /// weaker. The matter is turned around wherever it has gone through another `layer`: with infinity,
    /// never.
    pub fn along(&self, length: f64, layer: f64, parts: u32) -> Vec<[f64; 2]> {
        // Both as complex numbers. New light comes from the square of the first one, and takes from it.
        let slope = |at: f64, [a, b]: [[f64; 2]; 2]| {
            let turned = libm::floor(at / layer) % 2.0 != 0.0;
            let own = self.wave * self.square / 2.0 * if turned { -1.0 } else { 1.0 };
            let [from_new, from_old] = [-own / self.index[0], own / self.index[1]];
            let (sin, cos) = libm::sincos(self.mismatch() * at);
            // -i b conj(a) exp(i m z), and i a^2 exp(-i m z), with the signs that keep the energy.
            let times =
                |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
            let first = times(times(b, [a[0], -a[1]]), [cos, sin]);
            let second = times(times(a, a), [cos, -sin]);
            [
                [from_new * first[0], from_new * first[1]],
                [from_old * second[0], from_old * second[1]],
            ]
        };
        const FINE: u32 = 24;
        let step = length / f64::from(parts * FINE);
        let moved = |now: [[f64; 2]; 2], by: [[f64; 2]; 2], much: f64| {
            [0, 1].map(|i| [0, 1].map(|j| now[i][j] + much * by[i][j]))
        };
        let mut now = [[self.amplitude, 0.0], [0.0, 0.0]];
        let mut all = vec![];
        for part in 1..=parts * FINE {
            // Runge's midpoint rule. In the middle of a step nobody turns the matter around, if the parts
            // are fine enough.
            let at = f64::from(part - 1) * step;
            let half = moved(now, slope(at + 0.25 * step, now), step / 2.0);
            now = moved(now, slope(at + 0.5 * step, half), step);
            if part % FINE == 0 {
                all.push(now.map(|[x, y]| libm::hypot(x, y)));
            }
        }
        all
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

/// How wide a shadow a round metal rod casts: the light that it scatters, divided by how bright the
/// light is that falls on it. `radius` and the result are in waves. The first is for an electric field
/// along the rod, and the second for one across it.
pub fn metal_rod(radius: f64) -> [f64; 2] {
    let x = TAU * radius;
    let most = (x + 4.05 * libm::cbrt(x) + 4.0) as i32;
    // Bessel's functions of both kinds, and their slopes.
    let both = |n: i32| [libm::jn(n, x), libm::yn(n, x)];
    let mut sums = [0.0; 2];
    for n in 0..=most {
        let own = both(n);
        let [below, above] = [both(n - 1), both(n + 1)];
        let slopes = [0, 1].map(|i| (below[i] - above[i]) / 2.0);
        let times = if n == 0 { 1.0 } else { 2.0 };
        for (sum, [j, y]) in sums.iter_mut().zip([own, slopes]) {
            *sum += times * j * j / (j * j + y * y);
        }
    }
    sums.map(|sum| 4.0 / TAU * sum)
}

/// How many orders of Bessel's functions a round thing needs that has `x` radians of a wave in its
/// radius.
fn orders(x: f64) -> i32 {
    (x + 4.05 * libm::cbrt(x) + 6.0) as i32
}

/// The share of the wave of order `n` that a glass rod scatters. The sides are 1 and the index for an
/// electric field along it, and the index and 1 for one across.
fn rod_share(n: i32, x: f64, index: f64, [own, other]: [f64; 2]) -> [f64; 2] {
    // Bessel's functions of the first or the second kind and their slopes.
    let first = |x: f64| {
        [
            libm::jn(n, x),
            (libm::jn(n - 1, x) - libm::jn(n + 1, x)) / 2.0,
        ]
    };
    let second = [
        libm::yn(n, x),
        (libm::yn(n - 1, x) - libm::yn(n + 1, x)) / 2.0,
    ];
    let [inside, steep] = first(index * x);
    let part = |[value, slope]: [f64; 2]| own * inside * slope - other * steep * value;
    let [a, b] = [part(first(x)), part(second)];
    // `a / (a + i b)`
    let size = a * a + b * b;
    [a * a / size, -a * b / size]
}

/// How hard light pushes a round glass rod with an `index`, by the width of a black sheet on which it
/// pushes as hard. `radius` and the result are in waves. The first is for an electric field along the
/// rod, and the second for one across it.
///
/// The force on each unit of its length is this times the energy of the light in each unit of volume.
pub fn rod_push(index: f64, radius: f64) -> [f64; 2] {
    let x = TAU * radius;
    let most = orders(x);
    [[1.0, index], [index, 1.0]].map(|sides| {
        let all: Vec<[f64; 2]> = (0..=most + 1)
            .map(|n| rod_share(n, x, index, sides))
            .collect();
        // What it takes out of the light, without what still goes ahead.
        let mut sum = all[0][0];
        for pair in all.windows(2) {
            let [one, two] = [pair[0], pair[1]];
            sum += 2.0 * two[0] - 2.0 * (one[0] * two[0] + one[1] * two[1]);
        }
        4.0 / TAU * sum
    })
}

/// A [`Beam`](crate::Beam) in 2D that starts at 0 and goes along the first axis, with its electric
/// field out of the plane, as a sum of flat waves. Lengths are in waves.
#[derive(Clone, Debug, PartialEq)]
pub struct FlatWaves {
    /// The direction of each wave as an angle, and its amplitude at 0 as a complex number.
    waves: Vec<(f64, [f64; 2])>,
    power: f64,
}

impl FlatWaves {
    /// A beam with an amplitude of 1, a `width` and a `focus` as in [`Beam`](crate::Beam).
    pub fn new(width: f64, focus: Option<f64>) -> Self {
        // Everything comes again after this many waves to the side.
        let again = 60.0 + 8.0 * width;
        let many = again as i32;
        let parts = 1600;
        let long = 8.0 * width / f64::from(parts);
        let places: Vec<[f64; 3]> = (0..=parts)
            .map(|i| {
                let y = (f64::from(i) - f64::from(parts) / 2.0) * long;
                let ahead = focus.map_or(0.0, |far| far.abs() - libm::hypot(far, y));
                [y, ahead, libm::exp(-(y * y) / (width * width))]
            })
            .collect();
        let waves = (-many + 1..many)
            .map(|k| {
                let sin = f64::from(k) / again;
                let mut sum = [0.0; 2];
                for [y, ahead, strong] in &places {
                    let (im, re) = libm::sincos(TAU * (ahead - sin * y));
                    sum[0] += strong * re * long / again;
                    sum[1] += strong * im * long / again;
                }
                let angle = libm::asin(sin);
                // It starts from a sheet that is made for waves straight ahead. Others get more of the
                // electric half.
                let more = 0.5 + 0.5 / libm::cos(angle);
                (angle, sum.map(|x| more * x))
            })
            // Waves that go along the sheet are weak, and nobody waits for them.
            .filter(|(angle, _)| angle.abs() < 1.35)
            .collect::<Vec<_>>();
        let power = |(angle, [re, im]): &(f64, [f64; 2])| {
            0.5 * (re * re + im * im) * libm::cos(*angle) * again
        };
        Self {
            power: waves.iter().map(power).sum(),
            waves,
        }
    }

    /// Its power, for a mean energy of a half in each unit of volume where the amplitude is 1.
    pub fn power(&self) -> f64 {
        self.power
    }

    /// The field at a place as a complex number.
    pub fn field(&self, [x, y]: [f64; 2]) -> [f64; 2] {
        let mut sum = [0.0; 2];
        for (angle, amplitude) in &self.waves {
            let (sin, cos) = libm::sincos(*angle);
            let part = turned(*amplitude, TAU * (x * cos + y * sin));
            sum = [sum[0] + part[0], sum[1] + part[1]];
        }
        sum
    }

    /// The force of the beam on each unit of length of a round glass rod with an `index`, whose middle
    /// is at a place: ahead and to the side.
    ///
    /// The field around the rod is a sum of waves that come in from all sides and go out again, one for
    /// each order of Bessel's functions. The rod changes the phases of what goes out. Light carries as
    /// much momentum as energy, so the difference between what comes and what goes pushes the rod.
    pub fn push(&self, [x, y]: [f64; 2], radius: f64, index: f64) -> [f64; 2] {
        let round = TAU * radius;
        let most = orders(round);
        let mut before = vec![[0.0; 2]; 2 * most as usize + 2];
        for (angle, amplitude) in &self.waves {
            let (sin, cos) = libm::sincos(*angle);
            let here = turned(*amplitude, TAU * (x * cos + y * sin));
            for (n, sum) in (-most..).zip(&mut before) {
                let part = turned(here, f64::from(n) * (TAU / 4.0 - angle));
                *sum = [sum[0] + part[0], sum[1] + part[1]];
            }
        }
        let times =
            |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
        let after: Vec<[f64; 2]> = (-most..)
            .zip(&before)
            .map(|(n, own)| {
                let [re, im] = rod_share(n.abs(), round, index, [1.0, index]);
                times(*own, [1.0 - 2.0 * re, -2.0 * im])
            })
            .collect();
        // Each order with the next one, turned around.
        let pairs = |all: &[[f64; 2]]| {
            all.windows(2).fold([0.0; 2], |sum, pair| {
                let part = times(pair[0], [pair[1][0], -pair[1][1]]);
                [sum[0] + part[0], sum[1] + part[1]]
            })
        };
        let [before, after] = [pairs(&before), pairs(&after)];
        // `-i / (2 k)` times the difference.
        let part = 0.5 / TAU;
        [part * (after[1] - before[1]), part * (before[0] - after[0])]
    }
}

/// A complex number, turned by some radians.
fn turned([re, im]: [f64; 2], by: f64) -> [f64; 2] {
    let (sin, cos) = libm::sincos(by);
    [re * cos - im * sin, re * sin + im * cos]
}

/// How hard light pushes a glass ball with an `index`, by the area of a black sheet on which it pushes
/// as hard (Mie 1908 and Debye 1909). `radius` is in waves, and the result in waves squared.
///
/// The force is this times the energy of the light in each unit of volume.
pub fn ball_push(index: f64, radius: f64) -> f64 {
    let x = TAU * radius;
    let most = (x + 4.05 * libm::cbrt(x) + 6.0) as usize;
    // Riccati's functions of the first kind have to be found from above, and the others from below.
    let first = |x: f64| -> Vec<f64> {
        let top = most + 30 + x as usize;
        let mut all = vec![0.0; top + 2];
        all[top] = 1e-30;
        for n in (1..=top).rev() {
            all[n - 1] = (2 * n + 1) as f64 / x * all[n] - all[n + 1];
        }
        let scale = libm::sin(x) / all[0];
        // Where that is 0, the next one decides.
        let scale = if libm::sin(x).abs() > 0.5 {
            scale
        } else {
            (libm::sin(x) / x - libm::cos(x)) / all[1]
        };
        all.iter().map(|value| value * scale).collect()
    };
    let mut second = vec![libm::cos(x), libm::cos(x) / x + libm::sin(x)];
    for n in 1..=most + 1 {
        second.push((2 * n + 1) as f64 / x * second[n] - second[n - 1]);
    }
    let [outer, inner] = [first(x), first(index * x)];
    let slope = |all: &[f64], n: usize, x: f64| all[n - 1] - n as f64 / x * all[n];
    let share = |n: usize, own: f64, other: f64| {
        let steep = slope(&inner, n, index * x);
        let part = |all: &[f64]| own * inner[n] * slope(all, n, x) - other * steep * all[n];
        let [a, b] = [part(&outer), part(&second)];
        let size = a * a + b * b;
        [a * a / size, -a * b / size]
    };
    let mut sum = 0.0;
    let along = |a: [f64; 2], b: [f64; 2]| a[0] * b[0] + a[1] * b[1];
    for n in 1..=most {
        let [one, two] = [share(n, index, 1.0), share(n, 1.0, index)];
        let [next, last] = [share(n + 1, index, 1.0), share(n + 1, 1.0, index)];
        let k = n as f64;
        sum += (2.0 * k + 1.0) * (one[0] + two[0]);
        sum -= 2.0 * k * (k + 2.0) / (k + 1.0) * (along(one, next) + along(two, last));
        sum -= 2.0 * (2.0 * k + 1.0) / (k * (k + 1.0)) * along(one, two);
    }
    sum / TAU
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wide_beam_pushes_a_rod_like_a_flat_wave() {
        for (index, radius) in [(1.5, 0.3), (1.2, 1.1), (0.75, 0.6)] {
            let wide = FlatWaves::new(25.0, None);
            let [ahead, aside] = wide.push([3.0, 0.0], radius, index);
            let expected = 0.5 * rod_push(index, radius)[0];
            assert!((ahead / expected - 1.0).abs() < 5e-3, "{ahead} {expected}");
            assert!(aside.abs() < 1e-6 * ahead, "{aside}");
        }
    }

    #[test]
    fn a_narrow_beam_pulls_a_small_rod_to_where_it_is_bright() {
        // Rayleigh's force: half the polarisability times the slope of the mean square.
        let beam = FlatWaves::new(5.0, Some(8.0));
        let bright = |at| beam.field(at).iter().map(|x| x * x).sum::<f64>() / 2.0;
        let (index, radius) = (1.2_f64, 0.01);
        let [x, y, off] = [7.0, 0.4, 0.001];
        let slope = (bright([x, y + off]) - bright([x, y - off])) / (2.0 * off);
        let expected = 0.5 * (index * index - 1.0) * PI * radius * radius * slope;
        let [_, aside] = beam.push([x, y], radius, index);
        assert!(expected < 0.0);
        assert!((aside / expected - 1.0).abs() < 4e-3, "{aside} {expected}");
        // The beam starts as it should: 1 in its middle, and with the power of its shape.
        let start = beam.field([0.0, 0.0]);
        assert!(
            (libm::hypot(start[0], start[1]) - 1.0).abs() < 0.1,
            "{start:?}"
        );
        let shape = 0.5 * 5.0 * libm::sqrt(PI / 2.0);
        assert!((beam.power() / shape - 1.0).abs() < 0.1, "{}", beam.power());
    }

    #[test]
    fn light_doubles_along_the_way_as_the_short_formulas_say() {
        let weak = Doubling {
            amplitude: 0.01,
            wave: 7.0,
            square: 0.05,
            index: [1.5, 1.6],
        };
        let last = |all: Vec<[f64; 2]>| all.last().copied().unwrap_or_default();
        // One piece, and pieces that are turned around, while the first light stays as strong.
        let half = 0.5 * weak.flip();
        let [_, one] = last(weak.along(half, f64::INFINITY, 10));
        assert!((one / weak.after(half) - 1.0).abs() < 1e-3, "{one}");
        let long = 12.0 * weak.flip();
        let [_, many] = last(weak.along(long, weak.flip(), 60));
        assert!(
            (many / weak.after_flipping(long) - 1.0).abs() < 1e-2,
            "{many}"
        );
        // In step, until hardly any of the first light is left. The energy stays.
        let strong = Doubling {
            amplitude: 1.0,
            index: [1.5, 1.5],
            ..weak
        };
        for (i, [a, b]) in strong.along(20.0, f64::INFINITY, 10).iter().enumerate() {
            let far = 2.0 * (i as f64 + 1.0);
            assert!(
                (b / strong.after_all(far) - 1.0).abs() < 2e-3,
                "{b} at {far}"
            );
            assert!((a * a + b * b - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn standing_waves_waste_atoms() {
        let laser = Laser {
            gain: 0.3,
            loss: 0.02,
            width: 0.1,
            pump: 5e-4,
            stays: [0.5, 1000.0, 0.5],
        };
        // Where it is equally bright everywhere, nothing is different.
        let mut plain = Lasing {
            light: 1e-6,
            ..Lasing::default()
        };
        let mut even = Uneven::new(laser, vec![1.0; 3]);
        even.light = plain.light;
        // Standing waves, in steps along a quarter of one.
        let bright = (0..12).map(|i| {
            let cos = libm::cos((f64::from(i) + 0.5) / 12.0 * FRAC_PI_2);
            2.0 * cos * cos
        });
        let mut standing = Uneven::new(laser, bright.collect());
        standing.light = plain.light;
        for _ in 0..24_000 {
            plain = laser.after(plain, 0.5);
            even.go(0.5);
            standing.go(0.5);
        }
        assert!((even.light / plain.light - 1.0).abs() < 1e-12);
        assert!((even.all()[1] - plain.levels[1]).abs() < 1e-12);
        assert!((plain.light / laser.steady().light - 1.0).abs() < 1e-6);
        // If levels 1 and 3 are always empty, light that takes atoms down `x` times as often as all else
        // changes them leaves this much of the gain, as a mean over the wave.
        let left = |x: f64| (1.0 - 1.0 / (1.0 + 2.0 * x).sqrt()) / x;
        let falls = laser.pump + 1.0 / laser.stays[1];
        let x = laser.gain * standing.light / falls;
        let gain = laser.gain * laser.pump / falls * left(x);
        assert!((gain / laser.loss - 1.0).abs() < 2e-3, "{gain}");
        assert!(standing.light < 0.9 * plain.light);
    }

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
    fn rods_cast_shadows_twice_their_size() {
        // Large ones scatter what falls on them, and as much again to make the shadow.
        for shadow in metal_rod(60.0) {
            assert!((shadow / 240.0 - 1.0).abs() < 0.05, "{shadow}");
        }
        // A thin wire hardly matters to light with the electric field across it.
        let [along, across] = metal_rod(0.01);
        let x = TAU * 0.01_f64;
        let small = 0.75 * PI * PI * x * x * x * x / TAU;
        assert!((across / small - 1.0).abs() < 0.02 && along > 1000.0 * across);
    }

    #[test]
    fn small_things_are_pushed_as_rayleigh_said() {
        // The light that a small ball takes out goes evenly ahead and back, so all of it pushes.
        let (index, radius) = (1.5, 0.01);
        let x = TAU * radius;
        let bend = (index * index - 1.0) / (index * index + 2.0);
        let small = 8.0 / 3.0 * PI * radius * radius * libm::pow(x, 4.0) * bend * bend;
        let got = ball_push(index, radius);
        assert!((got / small - 1.0).abs() < 5e-3, "{got} {small}");
        let bend = (index * index - 1.0) * x * x / 4.0;
        let small = 4.0 / TAU * bend * bend * PI * PI;
        let got = rod_push(index, radius)[0];
        assert!((got / small - 1.0).abs() < 0.02, "{got} {small}");
        // From another program for Mie's series, after Bohren and Huffman (1983).
        for (index, x, expected) in [(1.5, 10.0, 0.740_924_8), (1.33, 3.0, 0.380_135_1)] {
            let radius = x / TAU;
            let got = ball_push(index, radius) / (PI * radius * radius);
            assert!((got / expected - 1.0).abs() < 1e-6, "{got} {expected}");
        }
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
