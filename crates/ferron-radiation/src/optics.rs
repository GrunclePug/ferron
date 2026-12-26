//! What clear things do with visible light: how fast it goes, where it ends, and where it turns.

use crate::RadiationError;

/// First and last wavelength of the tables \[nm\], and how many there are.
pub const WAVELENGTHS: (f64, f64, usize) = (250.0, 750.0, 101);

/// What one wavelength does.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Row {
    /// How much slower than in vacuum its waves go.
    pub index: f64,
    /// How much slower its photons go. Filled in from `index`.
    pub group: f64,
    /// Photons absorbed on a metre.
    pub absorb: f64,
    /// Photons turned by molecules on a metre (Rayleigh).
    pub rayleigh: f64,
    /// Photons turned by larger things on a metre, like dust, bubbles and dirt.
    pub mie: f64,
    /// Mean cosine of the angle that those turn by.
    pub forward: f64,
    /// Share of those that turn after a formula for larger dust (Liu), instead of the one of Henyey and
    /// Greenstein.
    pub liu: f64,
}

/// What a kind of matter does with light, by its wavelength.
#[derive(Clone, Debug, PartialEq)]
pub struct Optics {
    pub rows: Vec<Row>,
}

/// Light that matter gives off where something fast loses energy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flash {
    /// Photons for each MeV.
    pub photons: f64,
    /// Where most of them are \[nm\], and how wide they spread: the standard deviation.
    pub wavelength: [f64; 2],
    /// How long they take \[ns\], and the share of the first of two kinds.
    pub times: [f64; 2],
    pub share: f64,
    /// How much more the number of photons varies than it would by chance alone, from one flash of a
    /// MeV to the next, as a share. Crystals aren't quite proportional to the energy.
    pub uneven: f64,
}

impl Optics {
    /// Ask a function for each wavelength \[nm\]. It can leave `group` empty.
    ///
    /// # Errors
    ///
    /// If a number isn't finite, light would be faster than in vacuum, or a rate is negative.
    pub fn new(row: impl Fn(f64) -> Row) -> Result<Self, RadiationError> {
        let (first, last, count) = WAVELENGTHS;
        let step = (last - first) / (count - 1) as f64;
        let rows: Vec<Row> = (0..count)
            .map(|i| {
                let at = first + step * i as f64;
                let here = row(at);
                let slope = (row(at + 0.5).index - row(at - 0.5).index) / 1.0;
                Row {
                    group: here.index - at * slope,
                    ..here
                }
            })
            .collect();
        let fine = |row: &Row| {
            let Row {
                index,
                group,
                absorb,
                rayleigh,
                mie,
                forward,
                liu,
            } = *row;
            (1.0..10.0).contains(&index)
                && (1.0..10.0).contains(&group)
                && [absorb, rayleigh, mie]
                    .iter()
                    .all(|v| *v >= 0.0 && v.is_finite())
                && (-1.0..1.0).contains(&forward)
                && (0.0..=1.0).contains(&liu)
        };
        if let Some(i) = rows.iter().position(|row| !fine(row)) {
            return Err(RadiationError::Optics(first + step * i as f64));
        }
        Ok(Self { rows })
    }

    /// What a wavelength does.
    pub fn at(&self, nm: f64) -> Row {
        let (first, last, count) = WAVELENGTHS;
        let at = ((nm - first) / (last - first)).clamp(0.0, 1.0) * (count - 1) as f64;
        let low = (at as usize).min(count - 2);
        let t = at - low as f64;
        let mix =
            |get: fn(&Row) -> f64| get(&self.rows[low]) * (1.0 - t) + get(&self.rows[low + 1]) * t;
        Row {
            index: mix(|r| r.index),
            group: mix(|r| r.group),
            absorb: mix(|r| r.absorb),
            rayleigh: mix(|r| r.rayleigh),
            mie: mix(|r| r.mie),
            forward: mix(|r| r.forward),
            liu: mix(|r| r.liu),
        }
    }
}

/// Sellmeier's formula: wavelengths in micrometres.
fn sellmeier(nm: f64, terms: &[[f64; 2]]) -> f64 {
    let square = nm * nm * 1e-6;
    let sum: f64 = terms.iter().map(|[a, b]| a * square / (square - b)).sum();
    (1.0 + sum).sqrt()
}

/// Through points with straight lines between them.
fn through(points: &[[f64; 2]], x: f64) -> f64 {
    let above = points
        .partition_point(|p| p[0] <= x)
        .clamp(1, points.len() - 1);
    let ([x0, y0], [x1, y1]) = (points[above - 1], points[above]);
    y0 + (y1 - y0) * ((x - x0) / (x1 - x0)).clamp(0.0, 1.0)
}

/// Very clean water, as in Super-Kamiokande. Its speed after Daimon and Masumura (2007, at 20 °C), and
/// the rest as measured there (Abe et al. 2014, table 3), with the absorption of Pope and Fry (1997)
/// for wavelengths above 464 nm.
pub fn clean_water(nm: f64) -> Row {
    let [p0, p1, p2, p3] = [0.624, 2.96e7, 3.24e-2, 10.9];
    let [p4, p5, p6, p7, p8] = [8.51e7, 1.14e5, 1.00e-4, 4.62e6, 392.0];
    let fourth = nm * nm * nm * nm;
    let reds = [
        [464.0, 0.00981],
        [480.0, 0.0127],
        [500.0, 0.0204],
        [520.0, 0.0409],
        [540.0, 0.0474],
        [560.0, 0.0619],
        [580.0, 0.0896],
        [600.0, 0.2224],
        [620.0, 0.2755],
        [640.0, 0.3108],
        [660.0, 0.410],
        [680.0, 0.465],
        [700.0, 0.624],
        [750.0, 2.47],
    ];
    let absorb = if nm <= 464.0 {
        p0 * p1 / fourth + p0 * p2 * libm::pow(nm / 500.0, p3)
    } else {
        // Joined to the formula where it ends.
        let end = p0 * p1 / libm::pow(464.0, 4.0) + p0 * p2 * libm::pow(464.0 / 500.0, p3);
        through(&reds, nm) + (end - reds[0][1]) * libm::exp(-(nm - 464.0) / 20.0)
    };
    Row {
        index: sellmeier(
            nm,
            &[
                [5.684_027_565e-1, 5.101_829_712e-3],
                [1.726_177_391e-1, 1.821_153_936e-2],
                [2.086_189_578e-2, 2.620_722_293e-2],
                [1.130_748_688e-1, 1.069_792_721e1],
            ],
        ),
        absorb,
        rayleigh: p4 / fourth * (1.0 + p5 / (nm * nm)),
        mie: p6 * (1.0 + p7 / fourth * (nm - p8) * (nm - p8)),
        // Its light goes to the front only, with the cosine as its weight.
        forward: 2.0 / 3.0,
        ..Default::default()
    }
}

/// Ice deep under the South Pole at a depth where it is clear: Price and Woschnagg (2001) for its
/// speed, and lengths like those that IceCube measured (Aartsen et al. 2013) for the rest. `scatter`
/// and `absorb` are at 400 nm \[1/m\], where `scatter` is the effective one.
pub fn deep_ice(nm: f64, scatter: f64, absorb: f64) -> Row {
    let um = nm * 1e-3;
    let forward = 0.9;
    let effective = scatter * libm::pow(nm / 400.0, -0.898);
    // Dust, and the molecules of the ice in the infrared.
    let dust = absorb * libm::pow(nm / 400.0, -1.084);
    Row {
        index: 1.55749 - 1.57988 * um + 3.99993 * um * um - 4.68271 * um * um * um
            + 2.09354 * um * um * um * um,
        absorb: dust + 6954.0 * libm::exp(-6618.0 / nm),
        rayleigh: 0.0,
        mie: effective / (1.0 - forward),
        forward,
        liu: 0.45,
        ..Default::default()
    }
}

/// Air, from Ciddor (1996) for 15 °C at sea level. `share` is its density compared with that.
pub fn air(nm: f64, share: f64) -> Row {
    let square = 1e6 / (nm * nm);
    let more = 5_792_105.0 / (238.0185 - square) + 167_917.0 / (57.362 - square);
    let fourth = libm::pow(550.0 / nm, 4.0);
    Row {
        index: 1.0 + more * 1e-8 * share,
        absorb: 0.0,
        rayleigh: 1.16e-5 * fourth * share,
        ..Default::default()
    }
}

/// Fused quartz (Malitson 1965).
pub fn quartz(nm: f64) -> Row {
    Row {
        index: sellmeier(
            nm,
            &[
                [0.696_166_3, 0.004_679_148],
                [0.407_942_6, 0.013_512_063],
                [0.897_479_4, 97.934_002_5],
            ],
        ),
        absorb: 0.02,
        rayleigh: 1e-4 * libm::pow(550.0 / nm, 4.0),
        ..Default::default()
    }
}

/// Something clear with an index at 589 nm and one at 420 nm, that absorbs a share on each metre above
/// the wavelength where it becomes clear.
pub fn clear(nm: f64, red: f64, blue: f64, absorb: f64, edge: f64) -> Row {
    let square = 1.0 / (nm * nm);
    let (a, b) = (1.0 / (589.0 * 589.0), 1.0 / (420.0 * 420.0));
    // Cauchy's formula goes wrong in the ultraviolet, where nothing gets through anyway.
    let square = square.min(1.0 / (edge * edge));
    Row {
        index: red + (blue - red) * (square - a) / (b - a),
        absorb: absorb + 2000.0 * libm::exp(-(nm - edge) / 5.0).min(1.0),
        ..Default::default()
    }
}
