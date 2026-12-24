//! Light behind a slit in thick metal, worked out exactly.
//!
//! An evenly lit opening is a poor guess for a slit that is about as wide as the wave. Metal holds
//! the electric field along the slit at 0 on both of its sides, so what goes through is made of
//! waves that fit between them: half a wave, three halves, and so on. How strong each of them is
//! follows from the light outside, which has to have the same field and the same slope at both
//! ends of the slit.

use std::f64::consts::{FRAC_PI_2, PI};

use super::measure::Wavelet;

/// Points on the far side of a slit in metal this `thick`, for a wave with a strength of 1 that
/// falls straight on it. Its electric field points along the slit.
pub fn slit(from: f64, to: f64, wave: f64, thick: f64) -> Vec<Wavelet> {
    let wide = to - from;
    let modes = modes(wide, wave, thick);
    let light = |point: Wavelet| {
        let across = PI * (point.at - from) / wide;
        let [x, y] = (1..)
            .step_by(2)
            .zip(&modes)
            .fold([0.0, 0.0], |[x, y], (halves, mode)| {
                let here = libm::sin(f64::from(halves) * across);
                [x + mode[0] * here, y + mode[1] * here]
            });
        Wavelet {
            weight: point.weight * libm::hypot(x, y),
            way: libm::atan2(y, x) / (2.0 * PI) * wave,
            ..point
        }
    };
    Wavelet::opening(from, to, wave).map(light).collect()
}

/// How strong each of the waves in a slit is at its far end, as complex numbers: those with 1, 3,
/// 5, ... halves. The even ones don't fit light that falls straight on it.
fn modes(wide: f64, wave: f64, thick: f64) -> Vec<[f64; 2]> {
    let turn = 2.0 * PI / wave;
    // All that fit, and five that fade.
    let count = (wide / wave + 0.5) as usize + 5;
    let halves: Vec<f64> = (0..count).map(|i| (2 * i + 1) as f64).collect();

    // The slope that the light outside has for each wave in the opening. It comes from adding up
    // plane waves with every `along` the screen: the slower ones leave, the faster ones stay near.
    let spectrum = |i: usize, along: f64| {
        let own = PI * halves[i] / wide;
        let off = 0.5 * (own - along) * wide;
        let sinc = if off.abs() < 1e-6 {
            1.0
        } else {
            libm::sin(off) / off
        };
        let sign = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        sign * own * wide * sinc / (own + along)
    };
    let slopes = |steps: u32, upper: f64, plane: &dyn Fn(f64) -> [f64; 2]| {
        let mut sums = vec![0.0; count * count];
        let step = upper / f64::from(steps);
        for at in 0..steps {
            let [along, slope] = plane((f64::from(at) + 0.5) * step);
            let seen: Vec<_> = (0..count).map(|i| spectrum(i, turn * along)).collect();
            let weight = 2.0 / (PI * wide) * step * (turn * slope) * (turn * slope);
            for (i, sum) in sums.iter_mut().enumerate() {
                *sum += weight * seen[i / count] * seen[i % count];
            }
        }
        sums
    };
    let leaves = slopes(200, FRAC_PI_2, &|x| [libm::sin(x), libm::cos(x)]);
    // Far enough to have seen the narrowest wave in the slit.
    let last = 5.0 + 4.0 * halves[count - 1] * wave / wide;
    let stays = slopes(1000, libm::acosh(last), &|x| [libm::cosh(x), libm::sinh(x)]);

    // Both ends are alike, so the sum and the difference of the fields there don't mix.
    let end = |inside: &dyn Fn(f64) -> f64| {
        let mut rows = vec![vec![0.0; 2 * count + 1]; 2 * count];
        for i in 0..count {
            for j in 0..count {
                let (stay, leave) = (stays[i * count + j], leaves[i * count + j]);
                rows[i][j] = -stay;
                rows[i][count + j] = -leave;
                rows[count + i][j] = leave;
                rows[count + i][count + j] = -stay;
            }
            let own = PI * halves[i] / wide;
            let slope = inside(turn * turn - own * own);
            rows[i][i] += slope;
            rows[count + i][count + i] += slope;
            // The wave that falls on the metal, and the one it sends back.
            rows[count + i][2 * count] = 2.0 * turn * 4.0 / (PI * halves[i]);
        }
        solve(rows)
    };
    let half = 0.5 * thick;
    let sum = end(&|square| {
        let own = square.abs().sqrt();
        if square > 0.0 {
            own * libm::tan(own * half)
        } else {
            -own * libm::tanh(own * half)
        }
    });
    let difference = end(&|square| {
        let own = square.abs().sqrt();
        if own * half < 1e-6 {
            -1.0 / half
        } else if square > 0.0 {
            -own / libm::tan(own * half)
        } else {
            -own / libm::tanh(own * half)
        }
    });
    let far = |i: usize| 0.5 * (sum[i] - difference[i]);
    (0..count).map(|i| [far(i), far(count + i)]).collect()
}

/// Solve linear equations. Each row has the factors and then the right side.
fn solve(mut rows: Vec<Vec<f64>>) -> Vec<f64> {
    let count = rows.len();
    for column in 0..count {
        // The largest factor goes first, so that errors stay small.
        let largest = (column..count)
            .max_by(|a, b| rows[*a][column].abs().total_cmp(&rows[*b][column].abs()))
            .unwrap_or(column);
        rows.swap(column, largest);
        let first = rows[column].clone();
        for (i, row) in rows.iter_mut().enumerate() {
            if i != column {
                let part = row[column] / first[column];
                for (value, above) in row.iter_mut().zip(&first).skip(column) {
                    *value -= part * above;
                }
            }
        }
    }
    let answers = rows.iter().enumerate();
    answers.map(|(i, row)| row[count] / row[i]).collect()
}

#[cfg(test)]
mod tests {
    use super::super::measure::huygens;
    use super::*;

    #[test]
    fn equations_are_solved() {
        let rows = vec![
            vec![0.0, 2.0, 1.0, 7.0],
            vec![1.0, 1.0, 1.0, 6.0],
            vec![4.0, -1.0, 2.0, 8.0],
        ];
        for (found, known) in solve(rows).iter().zip([1.0, 2.0, 3.0]) {
            assert!((found - known).abs() < 1e-12, "{found} {known}");
        }
    }

    #[test]
    fn waves_in_a_slit_have_the_right_strength() {
        // From a separate program, with 30 waves that fade and 82000 plane waves outside.
        let found = modes(1.4, 1.0, 0.3);
        for (mode, known) in found.iter().zip([1.3378, 0.5647]) {
            let strength = libm::hypot(mode[0], mode[1]);
            assert!((strength - known).abs() < 5e-3, "{strength} {known}");
        }
        // Where a wave only just fits, nothing breaks.
        for [wide, wave] in [[0.5, 1.0], [1.5, 1.0], [1.0, 2.0]] {
            let all = modes(wide, wave, 0.3);
            assert!(all.iter().flatten().all(|x| x.is_finite()), "{all:?}");
        }
    }

    #[test]
    fn a_thin_crack_is_as_bright_as_it_should_be() {
        // In a thin sheet, the field in a crack much narrower than the wave is k sqrt(a^2 - y^2)
        // for a crack from -a to a (Rayleigh, 1897).
        let (wide, wave) = (0.02, 1.0);
        let points = slit(-0.5 * wide, 0.5 * wide, wave, 1e-5);
        let all = points.iter().map(|point| point.weight).sum::<f64>();
        let known = PI * PI / 4.0 * wide * wide / wave;
        assert!((all / known - 1.0).abs() < 0.03, "{all} {known}");
    }

    #[test]
    fn light_hardly_notices_the_sides_of_a_wide_slit() {
        let points = slit(-30.0, 30.0, 1.0, 0.1);
        let strength = huygens(1.0, &points, 5.0, 0.0);
        assert!((strength - 1.0).abs() < 0.12, "{strength}");
    }
}
