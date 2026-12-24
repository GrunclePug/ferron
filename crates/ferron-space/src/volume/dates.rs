//! Dates and clocks.
//!
//! Planets follow an even clock, and the turning Earth is a bad one: it fell behind by 69 seconds
//! between 1900 and 2020. So there are two times. Orbits use TDB, the time of JPL's ephemerides
//! (which stays within 2 ms of the time TT that atomic clocks give). Dates are in Universal Time
//! (UT1), which follows the Earth's rotation and stays within 0.9 s of the clocks on the wall
//! (UTC) since 1972.

use std::fmt;
use std::str::FromStr;

/// A day in seconds.
pub const DAY: f64 = 86_400.0;

/// A moment, as seconds of TDB since 2000-01-01 12:00 TDB.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default)]
pub struct Moment(pub f64);

/// A date in the Gregorian calendar and a time in Universal Time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Date {
    /// Year.
    pub year: i32,
    /// From 1 to 12.
    pub month: u32,
    /// From 1.
    pub day: u32,
    /// From 0 to 23.
    pub hour: u32,
    /// From 0 to 59.
    pub minute: u32,
    /// From 0, less than 60.
    pub second: f64,
}

/// First year in [`BEHIND`].
const FIRST_YEAR: f64 = 1900.0;

/// By how many seconds Universal Time is behind TT at the start of each year, as measured by the
/// United States Naval Observatory and the IERS (maia.usno.navy.mil/ser7), with their prediction
/// from 2027 on.
#[rustfmt::skip]
const BEHIND: [f64; 134] = [
    -2.70, -1.48, -0.08, 1.26, 2.59, 3.92, 5.20, 6.29, 7.68, 9.13, // 1900
    10.38, 11.64, 13.23, 14.69, 16.00, 17.19, 18.19, 19.13, 20.14, 20.86, // 1910
    21.41, 22.06, 22.51, 23.01, 23.46, 23.63, 23.95, 24.39, 24.34, 24.10, // 1920
    24.02, 23.98, 23.89, 23.93, 23.88, 23.91, 23.76, 23.91, 23.96, 24.04, // 1930
    24.35, 24.82, 25.30, 25.77, 26.27, 26.76, 27.27, 27.77, 28.25, 28.70, // 1940
    29.15, 29.57, 29.97, 30.36, 30.72, 31.07, 31.35, 31.68, 32.17, 32.67, // 1950
    33.15, 33.58, 33.99, 34.47, 35.03, 35.74, 36.55, 37.43, 38.29, 39.20, // 1960
    40.18, 41.17, 42.23, 43.37, 44.48, 45.48, 46.46, 47.52, 48.53, 49.59, // 1970
    50.54, 51.38, 52.17, 52.96, 53.79, 54.34, 54.87, 55.32, 55.82, 56.30, // 1980
    56.86, 57.57, 58.31, 59.12, 59.98, 60.79, 61.63, 62.30, 62.97, 63.47, // 1990
    63.83, 64.09, 64.30, 64.47, 64.57, 64.69, 64.85, 65.15, 65.46, 65.78, // 2000
    66.07, 66.32, 66.60, 66.91, 67.28, 67.64, 68.10, 68.59, 68.97, 69.22, // 2010
    69.36, 69.36, 69.29, 69.20, 69.18, 69.14, 69.11, 69.14, 69.34, 69.63, // 2020
    69.97, 70.32, 70.62, 70.98, // 2030
];

/// Seconds a year that are added after the end of [`BEHIND`]. Nobody knows better.
const LATER: f64 = 0.4;

/// By how many seconds Universal Time is behind TDB, for a time in Universal Time.
pub fn behind(universal: f64) -> f64 {
    let year = (2000.0 + (universal / DAY + 0.5) / 365.25 - FIRST_YEAR).max(0.0);
    let last = (BEHIND.len() - 1) as f64;
    if year >= last {
        return BEHIND[BEHIND.len() - 1] + LATER * (year - last);
    }
    let from = year as usize;
    let part = year - from as f64;
    BEHIND[from] * (1.0 - part) + BEHIND[from + 1] * part
}

impl Moment {
    /// The first and the last moment for which the places of the moons are right.
    pub const RANGE: [Self; 2] = [Self(-36_524.0 * DAY), Self(36_524.0 * DAY)];

    /// The moment with this many seconds of Universal Time since 2000-01-01 12:00.
    pub fn from_universal(universal: f64) -> Self {
        Self(universal + behind(universal))
    }

    /// Seconds of Universal Time since 2000-01-01 12:00.
    pub fn universal(self) -> f64 {
        self.0 - behind(self.0 - behind(self.0))
    }

    /// Centuries of 36525 days of TDB since 2000.
    pub fn centuries(self) -> f64 {
        self.0 / (36_525.0 * DAY)
    }

    /// The date.
    pub fn date(self) -> Date {
        // Rounded to a thousandth of a second, so that 12:00 doesn't become 11:59:59.9999.
        let since = (self.universal() * 1000.0).round() / 1000.0 + 0.5 * DAY;
        let days = (since / DAY).floor();
        let second = since - days * DAY;
        let (year, month, day) = from_days(days as i64);
        let whole = second.floor() as u32;
        Date {
            year,
            month,
            day,
            hour: whole / 3600,
            minute: whole / 60 % 60,
            second: second - f64::from(whole / 60 * 60),
        }
    }

    /// The nearest moment within [`Moment::RANGE`].
    pub fn in_range(self) -> Self {
        Self(self.0.clamp(Self::RANGE[0].0, Self::RANGE[1].0))
    }
}

impl From<Date> for Moment {
    fn from(date: Date) -> Self {
        let days = to_days(date.year, date.month, date.day) as f64 - 0.5;
        let seconds = f64::from(date.hour * 3600 + date.minute * 60) + date.second;
        Self::from_universal(days * DAY + seconds)
    }
}

/// Days since 2000-01-01, with years that start in March (Hinnant, "chrono-compatible low-level date
/// algorithms").
fn to_days(year: i32, month: u32, day: u32) -> i64 {
    let year = i64::from(year) - i64::from(month <= 2);
    let era = year.div_euclid(400);
    let of_era = year.rem_euclid(400);
    let of_year =
        (153 * (i64::from(month) + if month > 2 { -3 } else { 9 }) + 2) / 5 + i64::from(day) - 1;
    era * 146_097 + of_era * 365 + of_era / 4 - of_era / 100 + of_year - 730_425
}

fn from_days(days: i64) -> (i32, u32, u32) {
    let days = days + 730_425;
    let era = days.div_euclid(146_097);
    let of_era = days.rem_euclid(146_097);
    let year = (of_era - of_era / 1460 + of_era / 36_524 - of_era / 146_096) / 365;
    let of_year = of_era - (365 * year + year / 4 - year / 100);
    let part = (5 * of_year + 2) / 153;
    let day = of_year - (153 * part + 2) / 5 + 1;
    let month = if part < 10 { part + 3 } else { part - 9 };
    let year = year + era * 400 + i64::from(month <= 2);
    // Within a few thousand years of today.
    (year as i32, month as u32, day as u32)
}

impl fmt::Display for Date {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}-{:02}-{:02} {:02}:{:02}:{:02}",
            self.year,
            self.month,
            self.day,
            self.hour,
            self.minute,
            self.second.floor()
        )
    }
}

/// Why a text isn't a date.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("a date is written as 1999-08-11 or 1999-08-11T11:03:20, from 1900 to 2099, not {0:?}")]
pub struct NotADate(String);

impl FromStr for Date {
    type Err = NotADate;

    fn from_str(text: &str) -> Result<Self, NotADate> {
        let wrong = || NotADate(text.to_owned());
        let (date, time) = text.split_once(['T', ' ']).unwrap_or((text, "0:0"));
        let numbers = |text: &str, by: char| -> Option<Vec<u32>> {
            text.split(by).map(|part| part.parse().ok()).collect()
        };
        let date = numbers(date, '-').ok_or_else(wrong)?;
        let time = numbers(time, ':').ok_or_else(wrong)?;
        let ([year, month, day], [hour, minute, rest @ ..]) = (&date[..], &time[..]) else {
            return Err(wrong());
        };
        let second = match rest {
            [] => 0,
            [second] => *second,
            _ => return Err(wrong()),
        };
        let year = i32::try_from(*year).map_err(|_| wrong())?;
        let is_real = (1900..2100).contains(&year)
            && *hour < 24
            && *minute < 60
            && second < 60
            && (1..=12).contains(month)
            && *day > 0
            // The day after the last one of a month is another date.
            && from_days(to_days(year, *month, (*day).min(40))) == (year, *month, *day);
        if !is_real {
            return Err(wrong());
        }
        Ok(Self {
            year,
            month: *month,
            day: *day,
            hour: *hour,
            minute: *minute,
            second: f64::from(second),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_come_back() {
        for (text, days) in [
            ("2000-01-01T12:00:00", 0.0),
            // Julian dates from the tables of the eclipses.
            ("1999-08-11T00:00:00", 2_451_401.5 - 2_451_545.0),
            ("2026-08-12T00:00:00", 2_461_264.5 - 2_451_545.0),
            ("1900-03-01T06:00:00", 2_415_079.75 - 2_451_545.0),
            ("2096-02-29T18:00:00", 2_486_668.25 - 2_451_545.0),
        ] {
            let date: Date = text.parse().expect("a date");
            let moment = Moment::from(date);
            assert!((moment.universal() / DAY - days).abs() < 1e-9, "{text}");
            assert_eq!(moment.date().to_string(), text.replace('T', " "));
        }
        for wrong in [
            "",
            "1999",
            "1999-02-29",
            "1999-13-01",
            "2026-08-12T24:00",
            "1850-01-01",
        ] {
            assert!(wrong.parse::<Date>().is_err(), "{wrong}");
        }
    }

    #[test]
    fn the_earth_falls_behind() {
        let at = |text: &str| {
            let date: Date = text.parse().expect("a date");
            let moment = Moment::from(date);
            moment.0 - moment.universal()
        };
        // The first of each month in the file of the Naval Observatory.
        assert!(
            (at("1999-08-01") - 63.68).abs() < 0.1,
            "{}",
            at("1999-08-01")
        );
        assert!(
            (at("2026-08-01") - 69.17).abs() < 0.1,
            "{}",
            at("2026-08-01")
        );
        assert!((at("1933-07-01") - 23.91).abs() < 0.1);
        assert!(at("2099-01-01") > 90.0);
    }
}
