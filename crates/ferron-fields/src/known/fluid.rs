//! Formulas for light that goes almost straight ahead: beams that pull themselves together, and
//! fluids of light.

use std::f64::consts::{PI, SQRT_2, TAU};

/// The square of the size of Townes' profile, for `i u' + laplace u + |u|^2 u = 0`.
const TOWNES: f64 = 11.700_9;

/// How much more power than the least one a beam with Gauss' profile needs to collapse (Fibich and
/// Gaeta 2000).
const GAUSS: f64 = 1.896_2 / 1.862_25;

/// The power with which a beam in 3D holds itself together: with less it always spreads. `wave` and
/// `bend` are those of [`ParaxialSettings`](crate::ParaxialSettings), and the power is the
/// brightness times the area.
///
/// The second is what a beam with the profile `exp(-r^2 / w^2)` needs to collapse. Its other light
/// is left behind.
pub fn collapse(wave: f64, bend: f64) -> [f64; 2] {
    let least = TOWNES / (2.0 * wave * wave * bend);
    [least, GAUSS * least]
}

/// How wide a beam of any `power` is after going `ahead`, if the field starts as `exp(-r^2 / w^2)`
/// with w as the `waist`: the root of twice the mean of r^2. It is exact until the beam collapses
/// (Vlasov, Petrishchev and Talanov 1971).
pub fn beam_width(wave: f64, bend: f64, waist: f64, power: f64, ahead: f64) -> f64 {
    let part = 2.0 * ahead / (wave * waist * waist);
    let pull = power * wave * wave * bend / TAU;
    waist * libm::sqrt((1.0 + (1.0 - pull) * part * part).max(0.0))
}

/// Light that is equally bright everywhere, and pushes itself apart. The way ahead takes the place
/// of time, so that speeds are slopes: how far to the side for each unit of length ahead.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fluid {
    /// The radians of the light for each unit of length.
    pub wave: f64,
    /// By what part the index changes where the brightness is 1: below 0.
    pub bend: f64,
    /// How bright the light is.
    pub bright: f64,
}

impl Fluid {
    /// The speed of long waves of sound.
    pub fn sound(&self) -> f64 {
        libm::sqrt((-self.bend * self.bright).max(0.0))
    }

    /// The length over which light gets back to its brightness next to something dark.
    pub fn healing(&self) -> f64 {
        1.0 / (self.wave * self.sound())
    }

    /// How many radians a ripple goes through for each unit of length ahead, if it has `ripple`
    /// radians for each unit of length to the side (Bogoliubov 1947).
    pub fn ripple(&self, ripple: f64) -> f64 {
        let alone = ripple * ripple / (2.0 * self.wave);
        libm::hypot(alone, self.sound() * ripple)
    }

    /// A dark line that keeps its shape, and moves to the side with a `slope` below that of sound
    /// (Tsuzuki 1971): the field at a distance to the right of its middle, for a size of 1 far from
    /// it. The slower it is, the darker.
    pub fn dark_line(&self, away: f64, slope: f64) -> [f64; 2] {
        let sine = slope / self.sound();
        let cosine = libm::sqrt((1.0 - sine * sine).max(0.0));
        [cosine * libm::tanh(cosine * away / self.healing()), sine]
    }

    /// The size of the field at a distance from the middle of a vortex, for a size of 1 far from it.
    /// It is a fit that is right within a percent (Berloff 2004).
    pub fn vortex(&self, away: f64) -> f64 {
        let part = SQRT_2 * away / self.healing();
        let square = part * part;
        let last = 11.0 / 384.0 * square;
        let top = square * (11.0 / 32.0 + last);
        libm::sqrt(top / (1.0 + square / 3.0 + last * square))
    }

    /// The slope with which two vortices that turn against each other go on side by side, if they are
    /// much further `apart` than [`Fluid::healing`]. If they turn the same way, they go around each
    /// other this fast.
    pub fn pair(&self, apart: f64) -> f64 {
        1.0 / (self.wave * apart)
    }

    /// How fast bends in a dark line that stands still grow, for each unit of length ahead, if they
    /// have `ripple` radians for each unit of length along it. It breaks into vortices. Bends that are
    /// shorter than 2 pi times [`Fluid::healing`] don't grow (Kuznetsov and Turitsyn 1988).
    pub fn snake(&self, ripple: f64) -> f64 {
        // One half of the line's cross section, with the healing length as the unit.
        const PARTS: usize = 400;
        const LONG: f64 = 12.0;
        let part = ripple * self.healing();
        if part <= 0.0 || part >= 1.0 {
            return 0.0;
        }
        let step = LONG / PARTS as f64;
        let steep = 0.5 / (step * step);
        // Small changes of the real part u and of the imaginary part v follow u' = A v and v' = -B u,
        // where A and B are -d^2/2 + p, each with its own p.
        let raised = |i: usize, times: f64| {
            let tanh = libm::tanh((i as f64 + 0.5) * step);
            times * tanh * tanh - 1.0 + 0.5 * part * part
        };
        let applied = |times: f64, from: &[f64]| -> Vec<f64> {
            let at = |i: usize| from[i.min(PARTS - 1)];
            (0..PARTS)
                .map(|i| {
                    let sides =
                        at(i.saturating_sub(1)) + if i + 1 < PARTS { at(i + 1) } else { 0.0 };
                    (2.0 * steep + raised(i, times)) * from[i] - steep * sides
                })
                .collect()
        };
        // The one that grows is the largest eigenvalue of -A B. All are far below 0.2, so it is the
        // closest to that.
        const SHIFT: f64 = 0.2;
        let mut rows: Vec<Vec<f64>> = (0..PARTS)
            .map(|j| {
                let mut unit = vec![0.0; PARTS];
                unit[j] = 1.0;
                let mut column = applied(1.0, &applied(3.0, &unit));
                column[j] += SHIFT;
                column
            })
            .collect();
        // These are the columns, and so the rows of the matrix for the other order of A and B, which has
        // the same eigenvalues. It has two more places on each side of its middle.
        for i in 0..PARTS {
            for below in i + 1..(i + 3).min(PARTS) {
                let factor = rows[below][i] / rows[i][i];
                for j in i + 1..(i + 3).min(PARTS) {
                    let less = factor * rows[i][j];
                    rows[below][j] -= less;
                }
                rows[below][i] = factor;
            }
        }
        let mut shape = vec![1.0; PARTS];
        let mut size = 1.0;
        for _ in 0..60 {
            for i in 0..PARTS {
                for j in i.saturating_sub(2)..i {
                    shape[i] -= rows[i][j] * shape[j];
                }
            }
            for i in (0..PARTS).rev() {
                for j in i + 1..(i + 3).min(PARTS) {
                    shape[i] -= rows[i][j] * shape[j];
                }
                shape[i] /= rows[i][i];
            }
            size = shape.iter().map(|part| part * part).sum::<f64>().sqrt();
            shape.iter_mut().for_each(|part| *part /= size);
        }
        let square = SHIFT - 1.0 / size;
        libm::sqrt(square.max(0.0)) * self.sound() / self.healing()
    }

    /// How a weak [`Dent`](crate::Dent) is held back that moves with a `slope`, as in
    /// [`ParaxialTotals::push`](crate::ParaxialTotals::push) (Astrakharchik and Pitaevskii 2004).
    /// Below the speed of sound it is 0.
    pub fn drag(&self, slope: f64, width: f64, depth: f64) -> f64 {
        let (sound, wave) = (self.sound(), self.wave);
        if slope <= sound {
            return 0.0;
        }
        // Each wave that moves along with the dent takes momentum away. They go to all sides within
        // Mach's angle. With `sin` as the most of the sine, x = sin * sin(u).
        let most = 1.0 - sound * sound / (slope * slope);
        let parts = 2000;
        let mut sum = 0.0;
        for i in 0..parts {
            let turn = PI * ((f64::from(i) + 0.5) / f64::from(parts) - 0.5);
            let cosine = libm::cos(turn);
            let ripple = 2.0 * wave * slope * libm::sqrt(most) * cosine;
            let part = ripple * width / 2.0;
            let shape = PI * width * width * libm::exp(-part * part);
            sum += ripple * shape * shape * libm::sqrt(most) * cosine;
        }
        let sum = sum * PI / f64::from(parts);
        self.bright * wave * wave * depth * depth * sum / PI
    }
}

/// Light that flows over an edge, behind which its index is higher, and gets faster than its sound:
/// the exact flow that stays as it is (Larré, Recati, Carusotto and Pavloff 2012). Sound behind the
/// edge can't come back, as light can't from a black hole.
///
/// `mach` is the slope before the edge, divided by that of sound: below 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Waterfall {
    /// The light before the edge.
    pub before: Fluid,
    /// Its slope, divided by that of its sound.
    pub mach: f64,
}

impl Waterfall {
    /// By what part the index is higher behind the edge.
    pub fn depth(&self) -> f64 {
        let square = self.mach * self.mach;
        let sound = self.before.sound();
        sound * sound * (0.5 * square + 0.5 / square - 1.0)
    }

    /// The light behind the edge.
    pub fn behind(&self) -> Fluid {
        Fluid {
            bright: self.before.bright * self.mach * self.mach,
            ..self.before
        }
    }

    /// The slope behind the edge.
    pub fn slope_behind(&self) -> f64 {
        self.before.sound() / self.mach
    }

    /// The field at a distance behind the edge, or before it if that is below 0.
    pub fn field(&self, away: f64) -> [f64; 2] {
        let size = libm::sqrt(self.before.bright);
        let sound = self.before.sound();
        let turned = |[re, im]: [f64; 2], slope: f64| {
            let (sin, cos) = libm::sincos(self.before.wave * slope * away);
            [size * (re * cos - im * sin), size * (re * sin + im * cos)]
        };
        if away > 0.0 {
            return turned([0.0, -self.mach], self.slope_behind());
        }
        let [real, imaginary] = self.before.dark_line(away, self.mach * sound);
        turned([real, -imaginary], self.mach * sound)
    }
}

/// Vortices in a [`Fluid`] that comes back in at the other end of the grid. There have to be as many
/// that turn left as those that turn right.
#[derive(Clone, Debug, PartialEq)]
pub struct Whirls {
    /// How long the grid is along x and y.
    pub size: [f64; 2],
    /// Where each is, and 1 if it turns left, or -1 if it turns right.
    pub all: Vec<([f64; 2], f64)>,
}

impl Whirls {
    /// The logarithm of a wave around zero that is the same again after going around the grid, apart
    /// from its size: Jacobi's first theta function, as a product. Gives the angle, and how that
    /// changes along x and y, without the part that every vortex has around itself if `own`.
    fn around(&self, away: [f64; 2], own: bool) -> [f64; 3] {
        let scale = PI / self.size[0];
        let [x, y] = away.map(|part| part * scale);
        let (sin, cos) = libm::sincos(x);
        let (sinh, cosh) = (libm::sinh(y), libm::cosh(y));
        // sin(x + iy), and its logarithm's slope cos / sin.
        let first = [sin * cosh, cos * sinh];
        let mut angle = libm::atan2(first[1], first[0]);
        let mut slope = [0.0; 2];
        if !own {
            let top = [cos * cosh, -sin * sinh];
            slope = over(top, first);
        }
        let (sin, cos) = libm::sincos(2.0 * x);
        for turn in 1..=12 {
            let far = f64::from(turn) * self.size[1] / self.size[0];
            for side in [1.0, -1.0] {
                // 1 - q^(2n) exp(2i(x + iy)), and the same to the other side.
                let small = libm::exp(-TAU * far - side * 2.0 * y);
                let factor = [1.0 - small * cos, -side * small * sin];
                angle += libm::atan2(factor[1], factor[0]);
                let top = [2.0 * small * sin, -side * 2.0 * small * cos];
                let part = over(top, factor);
                slope = [slope[0] + part[0], slope[1] + part[1]];
            }
        }
        // The angle is the imaginary part of a function of x + iy.
        [angle, scale * slope[1], scale * slope[0]]
    }

    /// What is left of a flow through the whole grid, so that both ends fit together.
    fn drift(&self) -> f64 {
        let sum: f64 = self.all.iter().map(|(at, turn)| turn * at[0]).sum();
        -TAU * sum / (self.size[0] * self.size[1])
    }

    /// The phase of the light at a place.
    pub fn phase(&self, at: [f64; 2]) -> f64 {
        let each = self.all.iter().map(|(middle, turn)| {
            turn * self.around([at[0] - middle[0], at[1] - middle[1]], false)[0]
        });
        each.sum::<f64>() + self.drift() * at[1]
    }

    /// The light at a place, for a `fluid` with a size of 1 far from all vortices.
    pub fn field(&self, fluid: &Fluid, at: [f64; 2]) -> [f64; 2] {
        let size: f64 = self
            .all
            .iter()
            .map(|(middle, _)| {
                let near = |axis: usize| {
                    let away = at[axis] - middle[axis];
                    away - self.size[axis] * (away / self.size[axis]).round()
                };
                fluid.vortex(libm::hypot(near(0), near(1)))
            })
            .product();
        let (sin, cos) = libm::sincos(self.phase(at));
        [size * cos, size * sin]
    }

    /// The slope with which each is carried along by the others, if they are far from each other
    /// (Helmholtz), for light with this `wave`.
    pub fn slopes(&self, wave: f64) -> Vec<[f64; 2]> {
        let each = self.all.iter().enumerate().map(|(i, (at, _))| {
            let mut sum = [0.0, self.drift()];
            for (j, (other, turn)) in self.all.iter().enumerate() {
                let away = [at[0] - other[0], at[1] - other[1]];
                let [_, x, y] = self.around(away, i == j);
                sum = [sum[0] + turn * x, sum[1] + turn * y];
            }
            sum.map(|part| part / wave)
        });
        each.collect()
    }

    /// Where they are after going `ahead`, in this many steps (Runge and Kutta).
    pub fn after(&self, wave: f64, ahead: f64, steps: u32) -> Self {
        let step = ahead / f64::from(steps);
        let moved = |from: &Self, slopes: &[[f64; 2]], by: f64| {
            let mut next = from.clone();
            for ((at, _), slope) in next.all.iter_mut().zip(slopes) {
                *at = [at[0] + by * slope[0], at[1] + by * slope[1]];
            }
            next
        };
        let mut now = self.clone();
        for _ in 0..steps {
            let a = now.slopes(wave);
            let b = moved(&now, &a, step / 2.0).slopes(wave);
            let c = moved(&now, &b, step / 2.0).slopes(wave);
            let d = moved(&now, &c, step).slopes(wave);
            for (slopes, part) in [(a, 1.0), (b, 2.0), (c, 2.0), (d, 1.0)] {
                now = moved(&now, &slopes, part * step / 6.0);
            }
        }
        now
    }
}

/// One complex number divided by another.
fn over(top: [f64; 2], below: [f64; 2]) -> [f64; 2] {
    let square = below[0] * below[0] + below[1] * below[1];
    [
        (top[0] * below[0] + top[1] * below[1]) / square,
        (top[1] * below[0] - top[0] * below[1]) / square,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whirls_fit_into_an_endless_grid() {
        let whirls = Whirls {
            size: [30.0, 20.0],
            all: vec![
                ([4.0, 11.0], 1.0),
                ([9.0, 13.0], -1.0),
                ([22.0, 3.0], -1.0),
                ([20.0, 17.0], 1.0),
            ],
        };
        for at in [[1.0, 2.0], [14.0, 19.0], [25.0, 9.0]] {
            let here = whirls.phase(at);
            for shift in [[30.0, 0.0], [0.0, 20.0], [-30.0, 0.0]] {
                let there = whirls.phase([at[0] + shift[0], at[1] + shift[1]]);
                let turns = (there - here) / TAU;
                assert!((turns - turns.round()).abs() < 1e-9, "{turns}");
            }
        }
        // The slopes are those of the phase without the part of each itself.
        for ((at, turn), slope) in whirls.all.iter().zip(whirls.slopes(1.0)) {
            for axis in 0..2 {
                let near = [-1e-3, 1e-3].map(|away| {
                    let mut place = *at;
                    place[axis] += away;
                    let own = turn * libm::atan2(place[1] - at[1], place[0] - at[0]);
                    whirls.phase(place) - own
                });
                let step = near[1] - near[0];
                let got = (step - TAU * (step / TAU).round()) / 2e-3;
                assert!((got - slope[axis]).abs() < 1e-5, "{got} {slope:?}");
            }
        }
        // Two that are far from everything.
        let pair = Whirls {
            size: [4000.0, 3000.0],
            all: vec![([1990.0, 1500.0], 1.0), ([2010.0, 1500.0], -1.0)],
        };
        let fluid = Fluid {
            wave: 2.0,
            bend: -1.0,
            bright: 1.0,
        };
        for slope in pair.slopes(2.0) {
            assert!(slope[0].abs() < 1e-9, "{slope:?}");
            assert!(
                (slope[1] / fluid.pair(20.0) - 1.0).abs() < 1e-3,
                "{slope:?}"
            );
        }
    }

    #[test]
    fn bends_in_dark_lines_grow() {
        let fluid = Fluid {
            wave: 2.0,
            bend: -0.5,
            bright: 0.5,
        };
        // In units of the healing length and of the speed of sound.
        let growth = |part: f64| {
            let unit = fluid.sound() / fluid.healing();
            fluid.snake(part / fluid.healing()) / unit
        };
        // Long bends grow like ripple / sqrt(3) (Kadomtsev and Petviashvili).
        let slow = growth(0.1) / (0.1 / libm::sqrt(3.0));
        assert!((slow - 1.0).abs() < 0.06, "{slow}");
        // From the eigenvalues of the whole matrix, with steps that are half as long.
        for (part, known) in [(0.4, 0.1965), (0.7, 0.2616), (0.9, 0.2032)] {
            let growth = growth(part);
            assert!((growth - known).abs() < 2e-3, "{growth} {known}");
        }
        assert!(growth(0.99) < 0.09 && growth(1.01) == 0.0);
    }

    #[test]
    fn dents_are_only_held_back_by_waves() {
        let fluid = Fluid {
            wave: 3.0,
            bend: -0.5,
            bright: 0.7,
        };
        let sound = fluid.sound();
        assert!(fluid.drag(0.99 * sound, 0.1, 0.01) < 1e-12);
        // Of a tiny one, the whole can be written down.
        let (slope, width, depth) = (1.7 * sound, 1e-3, 0.02);
        let whole = PI * width * width * depth * fluid.wave;
        let known = fluid.bright * fluid.wave * whole * whole * (slope * slope - sound * sound);
        let off = fluid.drag(slope, width, depth) / (known / slope) - 1.0;
        assert!(off.abs() < 1e-4, "{off}");
    }

    #[test]
    fn a_waterfall_fits_together() {
        let before = Fluid {
            wave: 2.0,
            bend: -0.3,
            bright: 1.4,
        };
        let fall = Waterfall { before, mach: 0.4 };
        let slope = |at: f64| {
            let [a, b] = [fall.field(at - 1e-6), fall.field(at + 1e-6)];
            [(b[0] - a[0]) / 2e-6, (b[1] - a[1]) / 2e-6]
        };
        // The field and its slope go on over the edge.
        for part in 0..2 {
            let [low, high] = [fall.field(-1e-9)[part], fall.field(1e-9)[part]];
            assert!((low - high).abs() < 1e-6, "{low} {high}");
            let [low, high] = [slope(-1e-5)[part], slope(1e-5)[part]];
            assert!((low - high).abs() < 1e-3, "{low} {high}");
        }
        let behind = fall.behind().sound();
        assert!(fall.slope_behind() > behind);
    }
}
