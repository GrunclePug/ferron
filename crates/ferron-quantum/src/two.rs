//! Two particles on a line. They have one wave together, which is a wave in a plane: x is the place of
//! the first one, and y that of the second.
//!
//! So `PlainWave` and `Wave` move them as they are, with a potential that has what both do to each
//! other in it, as a function of `x - y`. For a second particle that is heavier by a factor, y is its
//! place times the root of that.
//!
//! Lists of amplitudes have the first particle's places next to each other, as the waves have them.

use ferron_core::Rng;

use crate::{Complex, fraction};

/// How many states each of two particles is in (Schmidt's number): 1 if each has a wave of its own, and
/// more if they are entangled. For a pair that is in one of two states together, like coins that
/// always agree, it is 2.
///
/// `wide` is how many places the first one can be at. The work grows with the square of the second
/// one's places, so leave some out if there are far more than the wave needs.
pub fn schmidt_number(field: &[Complex], wide: usize) -> f64 {
    let all: f64 = field.iter().map(|value| value.power()).sum();
    if all <= 0.0 {
        return 1.0;
    }
    // Places where the second one never is don't matter.
    let rows: Vec<(&[Complex], f64)> = field
        .chunks_exact(wide)
        .map(|row| (row, row.iter().map(|value| value.power()).sum::<f64>()))
        .filter(|(_, chance)| *chance > 1e-11 * all)
        .collect();
    // What the second one's states at two places have in common, squared, for all pairs of places.
    let mut sum = 0.0;
    for (i, (row, chance)) in rows.iter().enumerate() {
        sum += chance * chance;
        for (other, _) in &rows[..i] {
            sum += 2.0 * common(row, other);
        }
    }
    all * all / sum
}

/// The square of the size of the product of two lists.
fn common(a: &[Complex], b: &[Complex]) -> f64 {
    // A few sums side by side, which processors can do at once.
    let mut re = [0.0; 4];
    let mut im = [0.0; 4];
    for (a, b) in a.chunks(4).zip(b.chunks(4)) {
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            re[i] += a.re * b.re + a.im * b.im;
            im[i] += a.im * b.re - a.re * b.im;
        }
    }
    let [re, im] = [re, im].map(|sums| sums.iter().sum::<f64>());
    re * re + im * im
}

/// How likely each of two particles is at each place, whatever the other one does. The first list adds
/// up to 1, and so does the second.
pub fn each_alone(field: &[Complex], wide: usize) -> [Vec<f64>; 2] {
    let mut first = vec![0.0; wide];
    let mut second = vec![];
    for row in field.chunks_exact(wide) {
        let mut sum = 0.0;
        for (chance, value) in first.iter_mut().zip(row) {
            *chance += value.power();
            sum += value.power();
        }
        second.push(sum);
    }
    let all = second.iter().sum::<f64>().max(1e-300);
    first.iter_mut().for_each(|chance| *chance /= all);
    second.iter_mut().for_each(|chance| *chance /= all);
    [first, second]
}

/// Look where the first of two particles is, with an error of `blur` cells to both sides (one
/// standard deviation), and change the wave to what is left after that. Returns where it was seen, in
/// cells from the lower end.
///
/// The second one isn't touched, and somebody who only sees that one can't notice.
pub fn look_at_first(field: &mut [Complex], wide: usize, blur: f64, rng: &mut Rng) -> f64 {
    let [first, _] = each_alone(field, wide);
    // Where it is, and then by how much the look is off.
    let mut left = fraction(rng);
    let cell = first.iter().position(|chance| {
        left -= chance;
        left < 0.0
    });
    let cell = cell.unwrap_or(wide - 1) as f64;
    let off = libm::sqrt(-2.0 * libm::log(1.0 - fraction(rng)))
        * libm::cos(std::f64::consts::TAU * fraction(rng));
    let seen = cell + 0.5 + blur * off;
    keep_first_near(field, wide, seen, blur);
    seen
}

/// What such a look leaves of the wave if it says that the first particle is at `seen`. The sum of
/// all squares is how likely that was, by its density.
pub fn keep_first_near(field: &mut [Complex], wide: usize, seen: f64, blur: f64) {
    let most = 1.0 / libm::sqrt(blur * libm::sqrt(std::f64::consts::TAU));
    let keep: Vec<f64> = (0..wide)
        .map(|cell| {
            let off = (cell as f64 + 0.5 - seen) / blur;
            most * libm::exp(-0.25 * off * off)
        })
        .collect();
    for row in field.chunks_exact_mut(wide) {
        for (value, keep) in row.iter_mut().zip(&keep) {
            *value = *value * *keep;
        }
    }
}
