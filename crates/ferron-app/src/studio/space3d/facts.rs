//! What the sky does, next to what NASA says.

use ferron_space::solar::{
    AU_KM, BODY_EARTH, BODY_IO, BODY_JUPITER, BODY_MOON, BODY_SATURN, BODY_SUN, BODY_VENUS,
};
use ferron_space::volume::almanac::seen_from;
use ferron_space::volume::bodies::NAMES;
use ferron_space::volume::eclipses::{Eclipse, Of, center_of_shadow, sight};
use ferron_space::volume::orbits::Orbit;
use ferron_space::volume::presets::Stand;
use ferron_space::volume::{Almanac, Moment, View};

type Row = (&'static str, String);

/// Predictions by Fred Espenak, NASA's Goddard Space Flight Center (eclipse.gsfc.nasa.gov): the
/// day, the row, and the number.
const PREDICTED: [(&str, &str, &str); 10] = [
    ("1999-08-11", "NASA, at 11:03:00", "45.09 N 24.26 E"),
    ("1999-08-11", "NASA, smaller Moon", "2 min 23 s"),
    ("2026-08-12", "NASA, greatest", "17:45:54 UT"),
    ("2026-08-12", "NASA, there", "65.23 N 25.23 W"),
    ("2026-08-12", "NASA, smaller Moon", "2 min 18 s"),
    ("2026-03-03", "NASA, magnitude", "1.151"),
    ("2026-03-03", "NASA, total for", "58 min 18 s"),
    ("2012-06-06", "NASA, at 1:29:36", "554.4\""),
    ("2024-04-08", "NASA, greatest", "18:17:18 UT"),
    ("2024-04-08", "NASA, smaller Moon", "4 min 28 s"),
];

/// An angle in the unit that fits.
pub fn angle(radians: f64) -> String {
    let degrees = radians.to_degrees();
    match degrees {
        d if d.abs() >= 1.0 => format!("{d:.2}°"),
        d if d.abs() * 60.0 >= 1.0 => format!("{:.2}'", d * 60.0),
        d => format!("{:.2}\"", d * 3600.0),
    }
}

/// A distance in the unit that fits.
pub fn distance(km: f64) -> String {
    match km {
        km if km >= 0.1 * AU_KM => format!("{:.4} AU", km / AU_KM),
        km if km >= 1e6 => format!("{:.3} million km", km / 1e6),
        km if km >= 10.0 => format!("{km:.0} km"),
        km => format!("{:.0} m", km * 1000.0),
    }
}

/// A time in minutes and seconds.
fn minutes(seconds: f64) -> String {
    let whole = seconds.round() as u32;
    format!("{} min {:02} s", whole / 60, whole % 60)
}

/// A place on a map.
pub fn on_ground([latitude, longitude]: [f64; 2]) -> String {
    let side = |value: f64, plus, minus| if value < 0.0 { minus } else { plus };
    format!(
        "{:.2} {} {:.2} {}",
        latitude.abs(),
        side(latitude, 'N', 'S'),
        longitude.abs(),
        side(longitude, 'E', 'W')
    )
}

/// The time of the day, to a second.
pub fn clock(moment: Moment) -> String {
    let date = Moment(moment.0 + 0.5).date().to_string();
    format!("{} UT", date.split(' ').nth(1).unwrap_or_default())
}

/// An eclipse in a line.
pub fn title(eclipse: &Eclipse) -> String {
    let what = match eclipse.of {
        Of::Sun => "Sun",
        Of::Moon => "Moon",
    };
    let day = eclipse.greatest.date().to_string();
    let day = day.split(' ').next().unwrap_or_default();
    let kind = eclipse.kind.label();
    let first = kind[..1].to_uppercase();
    format!("{first}{} eclipse of the {what}, {day}", &kind[1..])
}

/// About what the camera looks at, and what goes on there.
pub fn of_view(
    view: &View,
    almanac: &Almanac,
    stand: &Stand,
    subject: usize,
    eclipse: Option<&Eclipse>,
) -> Vec<Row> {
    let mut rows = Vec::new();
    let away = view.bodies[subject].away.length();
    rows.push(("Looking at", NAMES[subject].to_owned()));
    rows.push(("Distance", distance(away)));
    rows.push(("As wide as", angle(2.0 * view.size_of(subject))));
    if subject != BODY_SUN {
        let lit = 50.0 * (1.0 + libm::cos(view.phase_of(subject)));
        rows.push(("Lit", format!("{lit:.1} %")));
    }
    // The formulas for the brightness know nothing of a shadow or of what is in front.
    let darkened = eclipse.is_some_and(|eclipse| match eclipse.of {
        Of::Moon => subject == BODY_MOON,
        Of::Sun => subject == BODY_SUN && matches!(stand, Stand::Ground { .. }),
    });
    if !darkened {
        rows.push(("Magnitude", format!("{:.1}", view.magnitude_of(subject))));
    }

    let places = almanac.places();
    let moment = almanac.moment();
    let day = moment.date().to_string();
    let day = day.split(' ').next().unwrap_or_default();
    match eclipse {
        Some(eclipse) if eclipse.of == Of::Sun => {
            if let Stand::Ground {
                body: BODY_EARTH,
                place,
                height,
            } = *stand
            {
                let here = sight(&places, moment, place, height);
                rows.push(("Covered here", format!("{:.1} %", 100.0 * here.covered())));
                rows.push(("The Sun is up by", format!("{:.1}°", here.altitude)));
            }
            if let Some(place) = center_of_shadow(&places, moment) {
                rows.push(("Middle of shadow", on_ground(place)));
            }
            rows.push(("Greatest", clock(eclipse.greatest)));
            rows.push(("There", on_ground(eclipse.place)));
            if eclipse.lasts > 0.0 {
                rows.push(("It lasts", minutes(eclipse.lasts)));
            }
        }
        Some(eclipse) => {
            rows.push(("Greatest", clock(eclipse.greatest)));
            rows.push(("Magnitude", format!("{:.3}", eclipse.magnitude)));
            if eclipse.lasts > 0.0 {
                rows.push(("Total for", minutes(eclipse.lasts)));
            }
        }
        None => {}
    }
    // From the middle of the Earth, as in the tables.
    let earth = places[BODY_EARTH].at;
    let toward = |body: usize| seen_from(&places[body], earth) - earth;
    let apart = toward(BODY_SUN).angle_between(toward(BODY_VENUS));
    if apart < 0.01 {
        rows.push(("From the Sun", angle(apart)));
    }
    if stand.body() == BODY_SATURN || subject == BODY_SATURN {
        let pole = view.bodies[BODY_SATURN].turn.z_axis;
        let above = |away: f64| angle(libm::asin(away.clamp(-1.0, 1.0)));
        let seen = &view.bodies[BODY_SATURN];
        rows.push(("Sun above rings", above(seen.sun.normalize().dot(pole))));
        rows.push(("We are above", above(-seen.away.normalize().dot(pole))));
    }
    if subject == BODY_JUPITER
        && let Some(orbit) = Orbit::of(&places, BODY_IO)
    {
        let hours = orbit.period / 3600.0;
        rows.push(("Io's round", format!("{hours:.2} h")));
        rows.push(("NASA, Io's round", "42.46 h".to_owned()));
    }
    for (date, name, value) in PREDICTED {
        // Only while it goes on, for eclipses.
        if date == day && (eclipse.is_some() || apart < 0.01) {
            rows.push((name, value.to_owned()));
        }
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_have_units_that_fit() {
        assert_eq!(angle(0.5_f64.to_radians()), "30.00'");
        assert_eq!(angle(2.0_f64.to_radians()), "2.00°");
        assert_eq!(angle((1.0_f64 / 3600.0).to_radians()), "1.00\"");
        assert_eq!(distance(384_400.0), "384400 km");
        assert_eq!(distance(AU_KM), "1.0000 AU");
        assert_eq!(distance(0.01), "10 m");
        assert_eq!(on_ground([65.17, -25.2]), "65.17 N 25.20 W");
        assert_eq!(minutes(138.2), "2 min 18 s");
    }
}
