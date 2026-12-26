//! The stars that one sees without a telescope, for others who draw a sky.

/// A star of the Bright Star Catalogue (Hoffleit and Warren 1991).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Star {
    /// Right ascension in degrees, for the equator of the year 2000.
    pub ascension: f64,
    /// Declination in degrees.
    pub declination: f64,
    /// Brightness (V) as a magnitude.
    pub magnitude: f64,
    /// Temperature in kelvin of a black body with its colour (B-V), by Ballesteros (2012).
    pub kelvin: f64,
}

/// All of them, the brightest first.
pub fn stars() -> Vec<Star> {
    include_str!("stars.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| {
            let mut numbers = line.split(' ').map(|word| word.parse::<f64>().ok());
            let mut next = || numbers.next().flatten();
            let (ascension, declination, magnitude, colour) = (next()?, next()?, next()?, next()?);
            let x = 0.92 * colour / 100.0;
            Some(Star {
                ascension: ascension / 1000.0,
                declination: declination / 1000.0,
                magnitude: magnitude / 100.0,
                kelvin: 4600.0 * (1.0 / (x + 1.7) + 1.0 / (x + 0.62)),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sirius is first, and all lines of the file are there.
    #[test]
    fn the_catalogue_is_read() {
        let stars = stars();
        let lines = include_str!("stars.txt").lines();
        assert_eq!(
            stars.len(),
            lines.filter(|line| !line.starts_with('#')).count()
        );
        let first = stars[0];
        assert!((first.ascension - 101.287).abs() < 1e-9 && first.magnitude == -1.46);
        assert!((9500.0..10_500.0).contains(&first.kelvin));
        assert!(stars.iter().all(|star| star.magnitude < 7.0));
        assert!(
            stars
                .windows(2)
                .all(|pair| pair[0].magnitude <= pair[1].magnitude)
        );
    }
}
