//! The permanent of a matrix: like a determinant, but with a plus everywhere. The amplitude for
//! several photons that go through mirrors and glass together is one.

use crate::Complex;

/// The permanent of `n` rows of `n` numbers, by Glynn's formula. Signs change in the order of
/// Gray's code, so that each of the `2^(n-1)` terms only takes one addition for each column.
///
/// # Panics
///
/// If there aren't `n` times `n` numbers, or more than 30 rows.
pub fn permanent(matrix: &[Complex], n: usize) -> Complex {
    assert!(matrix.len() == n * n && n <= 30, "a square matrix");
    if n == 0 {
        return Complex::ONE;
    }
    // Sums of the columns, in which each row has a sign. The first row always has a plus.
    let mut sums: Vec<Complex> = (0..n)
        .map(|column| (0..n).map(|row| matrix[row * n + column]).sum())
        .collect();
    let product = |sums: &[Complex]| sums.iter().fold(Complex::ONE, |all, sum| all * *sum);
    let mut total = product(&sums);
    let mut minus = 0_u32;
    for step in 1..1_u32 << (n - 1) {
        let row = step.trailing_zeros();
        minus ^= 1 << row;
        let by = if minus >> row & 1 == 1 { -2.0 } else { 2.0 };
        let first = (row as usize + 1) * n;
        for (sum, value) in sums.iter_mut().zip(&matrix[first..first + n]) {
            *sum += *value * by;
        }
        let term = product(&sums);
        if step % 2 == 1 {
            total -= term;
        } else {
            total += term;
        }
    }
    total * (1.0 / f64::from(1_u32 << (n - 1)))
}

/// The same as a sum over all ways to give each row a column of its own, which takes `n!` steps.
/// This is the reference for the fast ones.
///
/// # Panics
///
/// If there aren't `n` times `n` numbers.
pub fn slow_permanent(matrix: &[Complex], n: usize) -> Complex {
    fn go(matrix: &[Complex], n: usize, row: usize, taken: u32) -> Complex {
        if row == n {
            return Complex::ONE;
        }
        (0..n)
            .filter(|column| taken >> column & 1 == 0)
            .map(|column| matrix[row * n + column] * go(matrix, n, row + 1, taken | 1 << column))
            .sum()
    }
    assert_eq!(matrix.len(), n * n, "a square matrix");
    go(matrix, n, 0, 0)
}

/// A permanent in which rows and columns can also stay alone: the sum over all ways to pair some
/// rows with a column each, times the numbers in `row_alone` and `column_alone` for all others.
/// There can be more of one than of the other. With zeros for those that are alone it is the
/// permanent.
///
/// Laser light needs this: a photon that leaves can be one of the laser's.
///
/// # Panics
///
/// If the sizes don't fit together, or there are more than 20 columns.
pub fn loose_permanent(
    matrix: &[Complex],
    row_alone: &[Complex],
    column_alone: &[Complex],
) -> Complex {
    let (rows, columns) = (row_alone.len(), column_alone.len());
    assert!(matrix.len() == rows * columns && columns <= 20);
    // For each set of columns that are taken, the sum over all ways to do that with the rows so
    // far.
    let mut ways = vec![Complex::ZERO; 1 << columns];
    ways[0] = Complex::ONE;
    for (row, alone) in row_alone.iter().enumerate() {
        let numbers = &matrix[row * columns..][..columns];
        // From the largest set down, so that no row takes two columns.
        for taken in (0..ways.len()).rev() {
            let mut sum = ways[taken] * *alone;
            let mut left = taken;
            while left != 0 {
                let column = left.trailing_zeros() as usize;
                left &= left - 1;
                sum += ways[taken ^ 1 << column] * numbers[column];
            }
            ways[taken] = sum;
        }
    }
    ways.iter()
        .enumerate()
        .map(|(taken, sum)| {
            (0..columns)
                .filter(|column| taken >> column & 1 == 0)
                .fold(*sum, |all, column| all * column_alone[column])
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use ferron_core::Rng;

    use super::*;

    fn random(count: usize, rng: &mut Rng) -> Vec<Complex> {
        let mut number = || f64::from(rng.next_f32()) - 0.5;
        (0..count)
            .map(|_| Complex::new(number(), number()))
            .collect()
    }

    #[test]
    fn all_ways_agree() {
        let mut rng = Rng::new(1, 0);
        let mut worst: f64 = 0.0;
        for n in 0..=8 {
            let matrix = random(n * n, &mut rng);
            let slow = slow_permanent(&matrix, n);
            let none = vec![Complex::ZERO; n];
            for fast in [
                permanent(&matrix, n),
                loose_permanent(&matrix, &none, &none),
            ] {
                worst = worst.max((fast - slow).size() / slow.size());
            }
        }
        println!("permanents of up to 8 rows are off by {worst:.1e}");
        assert!(worst < 1e-13);
        // All ones: every one of the n! ways counts 1.
        let ones = vec![Complex::ONE; 100];
        assert!((permanent(&ones, 10).re - 3_628_800.0).abs() < 1e-6);
    }

    #[test]
    fn rows_and_columns_can_stay_alone() {
        let mut rng = Rng::new(2, 0);
        let [m, r, c] = [6, 2, 3].map(|count| random(count, &mut rng));
        // Two rows and three columns by hand.
        let mut sum = r[0] * r[1] * c[0] * c[1] * c[2];
        for (row, other) in [(0, 1), (1, 0)] {
            for column in 0..3 {
                let alone = [(column + 1) % 3, (column + 2) % 3].map(|i| c[i]);
                sum += m[row * 3 + column] * r[other] * alone[0] * alone[1];
            }
        }
        for a in 0..3 {
            for b in (0..3).filter(|b| *b != a) {
                sum += m[a] * m[3 + b] * c[3 - a - b];
            }
        }
        assert!((loose_permanent(&m, &r, &c) - sum).size() < 1e-14);
    }
}
