//! How a drop of water turns light, which is what makes a rainbow.
//!
//! Rays go into a ball of water, are reflected inside it once, twice or more often, and leave.
//! Near some angles many rays leave together: those are the bows. This is Descartes' and
//! Newton's explanation, with the strength of each ray by Fresnel's formulas for both directions
//! of polarization. It leaves out what needs waves: the small bows inside the first one, and the
//! bright spot straight ahead.

use std::f64::consts::PI;
use std::sync::LazyLock;

use super::spectrum::Glass;

/// Steps of the table over the angles from 0 to 180°, `DROP_ROWS` in the shader.
pub(super) const ROWS: usize = 720;
/// Wavelengths in the table, from 380 to 780 nm.
const COLOURS: usize = 33;
/// Most times that a ray meets the inside of the drop.
const MEETINGS: u32 = 7;

/// Angle that a ray is turned by, in radians, when it is reflected `inside` times in a drop with
/// this index of refraction. `offset` is its distance from the middle of the drop over the
/// radius.
pub fn turned_by(index: f64, offset: f64, inside: u32) -> f64 {
    let (outer, inner) = (libm::asin(offset), libm::asin(offset / index));
    2.0 * (outer - inner) + f64::from(inside) * (PI - 2.0 * inner)
}

/// Angle between a bow and the point opposite the Sun, in radians, for light that is reflected
/// `inside` times. Descartes found where the turning angle has its least value.
pub fn bow(index: f64, inside: u32) -> f64 {
    let k = f64::from(inside);
    let offset = ((k + 1.0).mul_add(k + 1.0, -(index * index)) / (k * (k + 2.0))).sqrt();
    let turned = turned_by(index, offset, inside) % (2.0 * PI);
    (PI - turned).abs()
}

/// Reflected part of the light at the surface, for each direction of polarization.
fn reflected(index: f64, offset: f64) -> [f64; 2] {
    let outer = (1.0 - offset * offset).max(0.0).sqrt();
    let inner = (1.0 - offset * offset / (index * index)).sqrt();
    let across = (outer - index * inner) / (outer + index * inner);
    let along = (index * outer - inner) / (index * outer + inner);
    [across * across, along * along]
}

/// Part of the light that a drop turns by each angle, for each steradian. Rows are angles.
fn scattering(index: f64) -> Vec<f64> {
    const RAYS: u32 = 60_000;
    let mut table = vec![0.0; ROWS];
    for ray in 0..RAYS {
        // Each ray stands for the same area of the drop.
        let offset = ((f64::from(ray) + 0.5) / f64::from(RAYS)).sqrt();
        let parts = reflected(index, offset);
        for meeting in 0..=MEETINGS {
            let part: f64 = parts
                .iter()
                .map(|r| match meeting {
                    0 => *r,
                    n => (1.0 - r) * (1.0 - r) * (0..n - 1).fold(1.0, |all, _| all * r),
                })
                .sum::<f64>()
                * 0.5;
            let turned = match meeting {
                0 => PI - 2.0 * libm::asin(offset),
                n => turned_by(index, offset, n - 1),
            };
            // The same angle to either side of the way it came.
            let around = turned.rem_euclid(2.0 * PI);
            let angle = around.min(2.0 * PI - around);
            let row = ((angle / PI * ROWS as f64) as usize).min(ROWS - 1);
            table[row] += part;
        }
    }
    let sum: f64 = table.iter().sum();
    for (row, value) in table.iter_mut().enumerate() {
        *value /= sum * step_size(row);
    }
    table
}

/// Solid angle of a row.
fn step_size(row: usize) -> f64 {
    let edge = |row: usize| libm::cos(row as f64 / ROWS as f64 * PI);
    2.0 * PI * (edge(row) - edge(row + 1))
}

static TABLES: LazyLock<Vec<Vec<f64>>> = LazyLock::new(|| {
    (0..COLOURS)
        .map(|colour| scattering(Glass::Water.index(wavelength(colour))))
        .collect()
});

fn wavelength(colour: usize) -> f64 {
    380.0 + 400.0 * colour as f64 / (COLOURS - 1) as f64
}

/// The tables for the shader at four wavelengths: first how much light turns by the angle of
/// each row, then the sum up to each row and its density, by which paths are chosen.
pub(super) fn tables(nanometres: [f64; 4]) -> Vec<[f32; 4]> {
    let tables = &*TABLES;
    let mut rows = Vec::with_capacity(2 * ROWS);
    for row in 0..ROWS {
        rows.push(nanometres.map(|nanometres| {
            let place = (nanometres - 380.0) / 400.0 * (COLOURS - 1) as f64;
            let place = place.clamp(0.0, (COLOURS - 1) as f64 - 1e-6);
            let (first, part) = (place as usize, place.fract());
            (tables[first][row] * (1.0 - part) + tables[first + 1][row] * part) as f32
        }));
    }
    let mut sum = 0.0;
    for row in 0..ROWS {
        let mean = tables.iter().map(|table| table[row]).sum::<f64>() / COLOURS as f64;
        sum += mean * step_size(row);
        rows.push([sum as f32, mean as f32, 0.0, 0.0]);
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bows of water at 42.4° for red and 40.6° for violet, and the second one at 50.4° and
    /// 53.6°, as textbooks give them.
    #[test]
    fn bows_are_where_descartes_put_them() {
        let red = Glass::Water.index(656.3);
        let violet = Glass::Water.index(400.0);
        for (index, inside, wanted) in [
            (red, 1, 42.4),
            (violet, 1, 40.6),
            (red, 2, 50.4),
            (violet, 2, 53.6),
        ] {
            let angle = bow(index, inside).to_degrees();
            println!("bow {inside} for an index of {index:.4}: {angle:.2}°");
            assert!((angle - wanted).abs() < 0.15, "{angle} not {wanted}");
        }
    }

    #[test]
    fn a_drop_keeps_all_light_and_is_brightest_at_the_bow() {
        let index = Glass::Water.index(600.0);
        let table = scattering(index);
        let sum: f64 = (0..ROWS).map(|row| table[row] * step_size(row)).sum();
        assert!((sum - 1.0).abs() < 1e-9);
        let angle = |row: usize| 180.0 - (row as f64 + 0.5) * 180.0 / ROWS as f64;
        let brightest = (0..ROWS)
            .filter(|row| (30.0..60.0).contains(&angle(*row)))
            .max_by(|a, b| table[*a].total_cmp(&table[*b]))
            .expect("rows");
        let expected = bow(index, 1).to_degrees();
        println!(
            "brightest at {:.2}°, bow at {expected:.2}°",
            angle(brightest)
        );
        assert!((angle(brightest) - expected).abs() < 0.3);
        // Between the bows it is dark (Alexander's band).
        let at = |wanted: f64| table[((180.0 - wanted) * ROWS as f64 / 180.0) as usize];
        assert!(at(46.5) < 0.15 * at(38.0), "{} {}", at(46.5), at(38.0));
    }
}
