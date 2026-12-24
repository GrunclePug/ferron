//! Places and dates that are worth a visit.

use ferron_core::glam::DVec3;

use super::almanac::Almanac;
use super::bodies::{RADII, on_surface, turn_of};
use super::camera::Camera;
use super::dates::Date;
use super::picture::Look;
use crate::solar::{AU_KM, BODY_EARTH, BODY_JUPITER, BODY_MOON, BODY_SATURN, BODY_SUN, BODY_VENUS};

/// Where one looks from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Stand {
    /// In space, and moving with a body.
    Around {
        /// The body.
        body: usize,
        /// The direction from it: longitude and latitude in degrees, along the plane of the
        /// Earth's orbit.
        side: [f64; 2],
        /// The distance from its middle in km.
        distance: f64,
    },
    /// On the ground of a body, or above it, and turning with it.
    Ground {
        /// The body.
        body: usize,
        /// Latitude and longitude in degrees, north and east.
        place: [f64; 2],
        /// Height above the ground in km.
        height: f64,
    },
}

/// Where one looks to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Gaze {
    /// Always at a body. From the ground, up is where the sky is. In space it is north of the
    /// Earth's orbit.
    Body(usize),
    /// To a side of the horizon in degrees from north over east, and so many degrees above it.
    Horizon([f64; 2]),
}

impl Stand {
    /// The body that it moves with.
    pub fn body(&self) -> usize {
        match *self {
            Self::Around { body, .. } | Self::Ground { body, .. } => body,
        }
    }

    /// Where that is at the moment of the almanac, and where up is.
    pub fn place(&self, almanac: &Almanac) -> (DVec3, DVec3) {
        let middle = almanac.places()[self.body()].at;
        match *self {
            Self::Around { side, distance, .. } => {
                let (sin, cos) = libm::sincos(side[0].to_radians());
                let (up, wide) = libm::sincos(side[1].to_radians());
                let away = DVec3::new(cos * wide, sin * wide, up);
                (middle + away * distance, DVec3::Z)
            }
            Self::Ground {
                body,
                place: [latitude, longitude],
                height,
            } => {
                let turn = turn_of(body, almanac.moment());
                let ground = on_surface(body, latitude, longitude, height);
                let up = ground - on_surface(body, latitude, longitude, height - 1.0);
                (middle + turn * ground, turn * up)
            }
        }
    }

    /// Where a direction points for one who stands there: degrees from north over east, and degrees
    /// above the horizon.
    pub fn bearing(&self, almanac: &Almanac, ahead: DVec3) -> [f64; 2] {
        let [north, east, up] = self.compass(almanac);
        let ahead = ahead.normalize();
        [
            libm::atan2(ahead.dot(east), ahead.dot(north)).to_degrees(),
            libm::asin(ahead.dot(up).clamp(-1.0, 1.0)).to_degrees(),
        ]
    }

    /// North, east and up. The axis of the body points north.
    fn compass(&self, almanac: &Almanac) -> [DVec3; 3] {
        let up = self.place(almanac).1.normalize();
        let pole = turn_of(self.body(), almanac.moment()).z_axis;
        let east = pole.cross(up).normalize_or(DVec3::X);
        [up.cross(east), east, up]
    }

    /// A camera there. `field` is the angle from the top to the bottom of the picture in degrees.
    pub fn camera(&self, almanac: &Almanac, gaze: Gaze, field: f64) -> Camera {
        let (place, up) = self.place(almanac);
        let field = field.to_radians();
        match gaze {
            Gaze::Body(body) => {
                let target = super::almanac::seen_from(&almanac.places()[body], place);
                Camera::at(place, target, up, field)
            }
            Gaze::Horizon([azimuth, altitude]) => {
                let [north, east, up] = self.compass(almanac);
                let (sin, cos) = libm::sincos(azimuth.to_radians());
                let (high, wide) = libm::sincos(altitude.to_radians());
                let ahead = (north * cos + east * sin) * wide + up * high;
                Camera::new(place, ahead, up, field)
            }
        }
    }
}

/// A scene.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Preset {
    /// Short name.
    pub slug: &'static str,
    /// Name.
    pub label: &'static str,
    /// What there is to see.
    pub about: &'static str,
    /// When, in Universal Time.
    pub date: Date,
    /// Where one looks from.
    pub stand: Stand,
    /// Where one looks to.
    pub gaze: Gaze,
    /// Angle from the top to the bottom of the picture, in degrees.
    pub field: f64,
    /// How long the film is exposed, in stops: 0 shows a white surface at the distance of the Earth
    /// as white, and each stop doubles the light.
    pub stops: f64,
    /// How the picture is taken.
    pub look: Look,
}

const fn date(year: i32, month: u32, day: u32, hour: u32, minute: u32, second: f64) -> Date {
    Date {
        year,
        month,
        day,
        hour,
        minute,
        second,
    }
}

/// All scenes.
pub fn presets() -> Vec<Preset> {
    let look = Look::default();
    let stars = Look {
        stars: 3000.0,
        ..look
    };
    vec![
        Preset {
            slug: "system",
            label: "Solar system",
            about: "All planets where they were on 1 January 2000, at their true distances. None of \
                    them is larger than a hundredth of a pixel from here.",
            date: date(2000, 1, 1, 12, 0, 0.0),
            stand: Stand::Around {
                body: BODY_SUN,
                side: [-100.0, 32.0],
                distance: 62.0 * AU_KM,
            },
            gaze: Gaze::Body(BODY_SUN),
            field: 52.0,
            stops: 3.0,
            look: Look {
                stars: 3e5,
                glare: 0.002,
                ..look
            },
        },
        Preset {
            slug: "earthrise",
            label: "Earthrise",
            about: "What Apollo 8 saw on 24 December 1968, from 110 km above the far side of the Moon.",
            date: date(1968, 12, 24, 16, 39, 40.0),
            stand: Stand::Ground {
                body: BODY_MOON,
                place: [-10.9, 114.0],
                height: 110.0,
            },
            gaze: Gaze::Body(BODY_EARTH),
            field: 11.0,
            stops: 0.9,
            look,
        },
        Preset {
            slug: "shadow",
            label: "Eclipse of 1999",
            about: "The shadow of the Moon on Europe on 11 August 1999.",
            date: date(1999, 8, 11, 11, 3, 0.0),
            stand: Stand::Around {
                body: BODY_EARTH,
                side: [122.0, 18.0],
                distance: 45_000.0,
            },
            gaze: Gaze::Body(BODY_EARTH),
            field: 18.5,
            stops: 0.6,
            look: stars,
        },
        Preset {
            slug: "totality",
            label: "Eclipse of 2026",
            about: "The Sun over the sea west of Iceland on 12 August 2026.",
            date: date(2026, 8, 12, 17, 46, 0.0),
            stand: Stand::Ground {
                body: BODY_EARTH,
                place: [65.17, -25.2],
                height: 0.01,
            },
            gaze: Gaze::Body(BODY_SUN),
            field: 3.2,
            stops: 5.5,
            look,
        },
        Preset {
            slug: "redmoon",
            label: "Red Moon",
            about: "The Moon in the shadow of the Earth on 3 March 2026. The only light there has gone \
                    through the Earth's air.",
            date: date(2026, 3, 3, 11, 22, 0.0),
            stand: Stand::Ground {
                body: BODY_EARTH,
                place: [20.0, -157.0],
                height: 3.0,
            },
            gaze: Gaze::Body(BODY_MOON),
            field: 0.85,
            stops: 14.0,
            look,
        },
        Preset {
            slug: "ring",
            label: "Eclipse on the Moon",
            about: "The same moment from the Moon: the Earth stands in front of the Sun, and its air \
                    glows with every sunrise and sunset at once.",
            date: date(2026, 3, 3, 11, 22, 0.0),
            stand: Stand::Ground {
                body: BODY_MOON,
                place: [0.0, 10.0],
                height: 0.01,
            },
            gaze: Gaze::Body(BODY_EARTH),
            field: 2.3,
            stops: 1.0,
            look: Look { steps: 32, ..stars },
        },
        Preset {
            slug: "crescent",
            label: "Earthshine",
            about: "The Moon three days after new. The light of the Earth falls on its dark side.",
            date: date(2026, 4, 19, 21, 0, 0.0),
            stand: Stand::Ground {
                body: BODY_EARTH,
                place: [28.3, -16.5],
                height: 3.5,
            },
            gaze: Gaze::Body(BODY_MOON),
            field: 0.85,
            stops: 12.0,
            look,
        },
        Preset {
            slug: "transit",
            label: "Venus in front",
            about: "Venus in front of the Sun on 6 June 2012. That happens again in 2117.",
            date: date(2012, 6, 6, 1, 29, 36.0),
            stand: Stand::Ground {
                body: BODY_EARTH,
                place: [20.7, -156.3],
                height: 3.0,
            },
            gaze: Gaze::Body(BODY_SUN),
            field: 0.7,
            stops: -14.4,
            look: Look { glare: 0.0, ..look },
        },
        Preset {
            slug: "jupiter",
            label: "Jupiter and Io",
            about: "Io and its shadow in front of Jupiter.",
            date: date(2026, 1, 14, 22, 55, 0.0),
            stand: Stand::Around {
                body: BODY_JUPITER,
                side: [-64.0, 3.0],
                distance: 1_400_000.0,
            },
            gaze: Gaze::Body(BODY_JUPITER),
            field: 7.4,
            stops: 5.2,
            look: stars,
        },
        Preset {
            slug: "saturn",
            label: "Saturn's rings",
            about: "The rings as Cassini measured them: optical depth every 40 km. The planet throws its \
                    shadow on them, and they throw theirs on the planet.",
            date: date(2016, 4, 25, 0, 0, 0.0),
            stand: Stand::Around {
                body: BODY_SATURN,
                side: [28.0, 24.0],
                distance: 420_000.0,
            },
            gaze: Gaze::Body(BODY_SATURN),
            field: 34.0,
            stops: 7.2,
            look: stars,
        },
    ]
}

/// The distance from which a body fills a part of the picture from top to bottom.
pub fn distance_to_fill(body: usize, field: f64, part: f64) -> f64 {
    RADII[body][0] / libm::sin((0.5 * part * field).to_radians().min(1.5))
}

/// Bodies that one can look at from close by, with a name for each.
pub const TARGETS: [usize; 5] = [BODY_SUN, BODY_VENUS, BODY_EARTH, BODY_JUPITER, BODY_SATURN];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::{Moment, View};

    #[test]
    fn every_scene_shows_what_it_looks_at() {
        let mut names = std::collections::BTreeSet::new();
        for preset in presets() {
            assert!(names.insert(preset.slug), "{} twice", preset.slug);
            let mut almanac = Almanac::new();
            almanac
                .go_to(Moment::from(preset.date))
                .expect("no collision");
            let camera = preset.stand.camera(&almanac, preset.gaze, preset.field);
            let view = View::new(&almanac, camera);
            if let Gaze::Body(body) = preset.gaze {
                let (place, _) = camera
                    .project(view.bodies[body].away)
                    .expect("it is in front");
                assert!(place.length() < 0.01, "{}: {place}", preset.slug);
                // The same direction by its angles.
                let bearing = preset.stand.bearing(&almanac, camera.ahead);
                let same = preset
                    .stand
                    .camera(&almanac, Gaze::Horizon(bearing), preset.field);
                assert!(same.ahead.distance(camera.ahead) < 1e-9, "{}", preset.slug);
            }
        }
    }
}
